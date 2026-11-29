"""CelebA learned probes (post-hoc, 2026-11-30): train on head-zoo dev seeds, early-stop on other dev seeds,
then score once on seeds 16-19 against the fixed probes.

    .venv/bin/python scripts/celeba/learn_probes.py --variant generator --name generator_k64
    .venv/bin/python scripts/celeba/learn_probes.py --variant anchored_direct --anchor-eps 16 --probe-lr 3e-3 \\
        --name anchored_direct_k64_eps16
    ... --eval-only        # only the evaluation step (probes from an earlier run)
    ... --epochs 1 --limit 300 --name pilot   # timing pilot (skips the evaluation)

Protocol (user, 2026-11-30: no new test seeds): probes + joint head trained on the head-zoo models of
--train-seeds (default dev 0-11), epoch chosen on --val-seeds (dev 12-15), main rho grid only, heads only
(fine-tuned weights were not kept). Evaluation: the exported uint8 probes are embedded as in the zoo
(features.embed, fp16 autocast) and fed to every saved head (zoo.reload_head, numpy); the 4 detector heads
with the CelebA chosen hyperparameters (results/celeba/meta/chosen_hparams.json) are fitted on all dev
seeds 0-15 and score seeds 16-19, for the learned probes, their starting point and the fixed probes
(faces = the anchors of the anchored variants, tier0). Seeds 16-19 were already spent by the CelebA
meta-classifier job (94125), so these are post-hoc numbers.

Outputs: results/celeba/learned/<name>/{config.json, history.json, probes.png, eval_test/{results.csv,
summary.md, predictions.csv}}; probe arrays + source weights in artifacts/celeba/learned/<name>/.
"""

import argparse
import csv
import functools
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from shortcut_probe.celeba import descriptors as celeba_desc
from shortcut_probe.celeba.attrs import load_attr_table
from shortcut_probe.celeba.backbones import build_backbone
from shortcut_probe.celeba.config import load_config
from shortcut_probe.celeba.features import embed, load_features, feature_path
from shortcut_probe.celeba.learned import CelebALearnConfig, VARIANT_IDS, learn_celeba_probes, load_zoo
from shortcut_probe.celeba.zoo import Context, Spec, part_root, reload_head

print = functools.partial(print, flush=True)  # noqa: A001
HEADS = ("lr", "mlp", "rf", "mtl")


def seeds_arg(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def probe_sheet(path: Path, rows: list[tuple[str, np.ndarray]], n: int = 8) -> None:
    from PIL import Image, ImageDraw
    s = rows[0][1].shape[1] // 2
    pad = 90
    img = Image.new("RGB", (pad + n * s, len(rows) * s), "white")
    draw = ImageDraw.Draw(img)
    for r, (label, probes) in enumerate(rows):
        draw.text((4, r * s + s // 2 - 6), label, fill="black")
        for i in range(min(n, len(probes))):
            img.paste(Image.fromarray(probes[i]).resize((s, s), Image.BILINEAR), (pad + i * s, r * s))
    img.save(path)


def zoo_logp(cfg, ctx: Context, probes: np.ndarray, device, ids: list[str], log=print) -> np.ndarray:
    """[N, len(probes), 2] log-probs of the saved heads `ids` on uint8 probes, as the zoo computes them."""
    root = part_root(cfg, "heads")
    feats = {}
    for b in cfg.backbones:
        bb = build_backbone(b).to(device)
        feats[b] = embed(bb, probes, device)
        del bb
        torch.cuda.empty_cache() if device.type == "cuda" else None
    out, start = [], time.perf_counter()
    for i, mid in enumerate(ids):
        rec = json.loads((root / mid / "metrics.json").read_text())["spec"]
        spec = Spec(rec["kind"], int(rec["mapping_id"]), float(rec["rho"]), int(rec["seed"]))
        out.append(reload_head(spec, root, ctx).log_proba(feats[spec.backbone]).astype(np.float32))
        if (i + 1) % 1000 == 0:
            log(f"  eval descriptors: {i + 1}/{len(ids)} ({time.perf_counter() - start:.0f}s)")
    return np.stack(out)


def evaluate(cfg, args, out: Path, art: Path, device) -> None:
    from joblib import Parallel, delayed

    from shortcut_probe.detector.final import score_setting
    from shortcut_probe.probes.descriptor import featurize
    ev = out / "eval_test"
    if (ev / "results.csv").exists() and not args.force:
        raise SystemExit(f"{ev}/results.csv exists (scored once already; --force to redo)")
    hp = json.loads((cfg.results_dir / "meta" / "chosen_hparams.json").read_text())["heads"]
    logp_fixed, meta, _ = celeba_desc.load(cfg.out_dir / "descriptors" / f"descriptors_k{cfg.probe_k}_s{cfg.seed}.npz")
    keep = (~np.isin(meta["rho"].astype(float), list(cfg.extra_rhos)) & (meta["head"] != "ft")
            & np.isin(meta["seed"].astype(int), list(cfg.dev_seeds) + list(cfg.test_seeds)))
    meta = {k: v[keep] for k, v in meta.items()}
    logp = {k: v[keep] for k, v in logp_fixed.items()}
    learned, initial = np.load(art / "probes.npy"), np.load(art / "probes_init.npy")
    print(f"evaluation: {len(meta['id'])} head models (dev {sorted(cfg.dev_seeds)} -> test {sorted(cfg.test_seeds)})")
    table = load_attr_table(cfg.data_dir)
    both = zoo_logp(cfg, Context(cfg, table), np.concatenate([learned, initial]), device, list(meta["id"]))
    logp["learned"], logp["learned_init"] = both[:, :len(learned)], both[:, len(learned):]
    assert np.isfinite(both).all()
    groups = {"learned": ["learned"], "learned_init": ["learned_init"], "faces": ["faces"],
              "tier0": cfg.probe_groups["tier0"]}
    dev = np.isin(meta["seed"].astype(int), list(cfg.dev_seeds))
    test = np.isin(meta["seed"].astype(int), list(cfg.test_seeds))
    md, mt = ({k: v[m] for k, v in meta.items()} for m in (dev, test))
    rows, jobs = [], []
    for g, kinds in groups.items():
        for variant in ("logp", "entropy"):
            x = np.concatenate([featurize(logp[k], variant) for k in kinds], axis=1)
            for head in HEADS:
                rows.append({"probes": g, "variant": variant, "head": head})
                jobs.append(delayed(score_setting)(x[dev], md, x[test], mt, head, hp[head]))
    print(f"scoring {len(jobs)} settings")
    for row, res in zip(rows, Parallel(n_jobs=args.jobs)(jobs)):
        row["result"] = res
    ev.mkdir(parents=True, exist_ok=True)
    with open(ev / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["probes", "variant", "head", "n_train", "n_test", "n_features", "mapping_acc", "reliance_spearman",
                    "reliance_spearman_within_rho", "reliance_r2", "reliance_mae"])
        for r in rows:
            res = r["result"]
            w.writerow([r["probes"], r["variant"], r["head"], res["n_train"], res["n_test"], res["n_features"],
                        res["mapping"]["acc"], res["reliance"]["spearman"], res["reliance"]["spearman_within_rho"],
                        res["reliance"]["r2"], res["reliance"]["mae"]])
    with open(ev / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["probes", "variant", "head", "id", "kind", "rho", "seed", "mapping_true", "mapping_pred",
                    "reliance_true", "reliance_pred"])
        for r in rows:
            p = r["result"]["predictions"]
            for i in range(len(mt["id"])):
                w.writerow([r["probes"], r["variant"], r["head"], mt["id"][i], mt["kind"][i], mt["rho"][i], mt["seed"][i],
                            mt["mapping_id"][i], p["mapping"][i], f"{mt['reliance'][i]:.4f}", f"{p['reliance'][i]:.4f}"])
    fmt = lambda v: "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"  # noqa: E731
    kinds = sorted(set(mt["kind"].tolist()))
    lines = [f"# CelebA learned probes `{out.name}` — seeds {sorted(cfg.test_seeds)} (post-hoc)", "",
             f"Detector heads fitted on {int(dev.sum())} dev head models (seeds 0-15), scored on {int(test.sum())} "
             f"models of seeds 16-19 with the CelebA chosen hyperparameters. learned_init = the probes before "
             f"training; faces / tier0 = fixed probes. Mapping chance 0.125. Run {datetime.now():%Y-%m-%d %H:%M}.", "",
             "| probes | variant | head | mapping acc | reliance Spearman | within-ρ |", "|---|---|---|---|---|---|"]
    for r in rows:
        m, rel = r["result"]["mapping"], r["result"]["reliance"]
        lines.append(f"| {r['probes']} | {r['variant']} | {r['head']} | {fmt(m['acc'])} | {fmt(rel['spearman'])} | "
                     f"{fmt(rel['spearman_within_rho'])} |")
    lines += ["", "## By model kind (logp, mtl head; mapping acc / reliance Spearman)", "",
              "| probes | " + " | ".join(kinds) + " |", "|---|" + "---|" * len(kinds)]
    for r in (r for r in rows if r["variant"] == "logp" and r["head"] == "mtl"):
        m, rel = r["result"]["mapping"], r["result"]["reliance"]
        lines.append(f"| {r['probes']} | " + " | ".join(f"{fmt(m['acc_by_kind'].get(k))} / "
                                                     f"{fmt(rel['spearman_by_kind'].get(k))}" for k in kinds) + " |")
    (ev / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--variant", default="generator", choices=list(VARIANT_IDS))
    p.add_argument("--name", required=True, help="run name: results/celeba/learned/<name>")
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--train-seeds", default="0-11")
    p.add_argument("--val-seeds", default="12-15")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-models", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--probe-lr", type=float, default=None)
    p.add_argument("--anchor-eps", type=float, default=16.0, help="anchored_*: max change in 1/255 units")
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="at most this many train / val models (pilot); skips eval")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    cfg = load_config(args.config)
    device = torch.device(args.device)
    out, art = cfg.results_dir / "learned" / args.name, cfg.out_dir / "learned" / args.name
    out.mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)
    train_seeds, val_seeds = seeds_arg(args.train_seeds), seeds_arg(args.val_seeds)
    if set(train_seeds + val_seeds) & set(cfg.test_seeds) or not set(train_seeds + val_seeds) <= set(cfg.dev_seeds):
        raise SystemExit("train / val seeds must be dev seeds (never the test seeds)")

    if not args.eval_only:
        print(f"== {args.name}: {args.variant}, k {args.k}, device {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'})")
        t0 = time.perf_counter()
        root = part_root(cfg, "heads")
        heads, meta = load_zoo(root, train_seeds, cfg.rho_grid, limit=args.limit)
        val_heads, val_meta = load_zoo(root, val_seeds, cfg.rho_grid, limit=args.limit and max(args.limit // 3, 16))
        heads = [h.to(device) for h in heads]
        val_heads = [h.to(device) for h in val_heads]
        names = sorted(set(meta["backbone"].tolist()) | set(val_meta["backbone"].tolist()))
        backbones = {b: build_backbone(b).to(device) for b in names}
        has_svm = set(meta["backbone"][meta["head"] == "svm"].tolist()) | set(val_meta["backbone"][val_meta["head"] == "svm"].tolist())
        tables = {b: torch.from_numpy(np.array(load_features(feature_path(cfg, b)))).to(device) for b in has_svm}
        print(f"  setup {time.perf_counter() - t0:.0f}s: {len(heads)} train / {len(val_heads)} val models, backbones {names}")
        anchors = None
        if args.variant.startswith("anchored_"):
            from shortcut_probe.celeba.probes import load_probes, probes_path
            anchors = load_probes(probes_path(cfg))["faces"][:args.k]
        lc = CelebALearnConfig(variant=args.variant, k=args.k, epochs=args.epochs, batch_models=args.batch_models,
                               lr=args.lr, probe_lr=args.probe_lr, patience=args.patience, seed=args.seed,
                               anchor_eps=args.anchor_eps, chunk=args.chunk)
        res = learn_celeba_probes(heads, meta, val_heads, val_meta, backbones, tables, lc, cfg.image_size, device,
                                  anchors, log=print)
        np.save(art / "probes.npy", res["probes"])
        np.save(art / "probes_init.npy", res["initial_probes"])
        torch.save(res["source_state"], art / "source.pt")
        (out / "config.json").write_text(json.dumps({**res["config"], "train_seeds": train_seeds, "val_seeds": val_seeds,
                                                     "n_train": len(heads), "n_val": len(val_heads), "limit": args.limit,
                                                     "best_epoch": res["best_epoch"], "best": res["best"],
                                                     "minutes": (time.perf_counter() - t0) / 60}, indent=1))
        (out / "history.json").write_text(json.dumps(res["history"], indent=1))
        rows = [("start", res["initial_probes"]), ("learned", res["probes"])]
        if anchors is not None:
            diff = np.clip(128 + 4 * (res["probes"].astype(int) - anchors.astype(int)), 0, 255).astype(np.uint8)
            rows.append(("change x4", diff))
        probe_sheet(out / "probes.png", rows)
        print(f"== trained in {(time.perf_counter() - t0) / 60:.1f} min, best epoch {res['best_epoch']}: {res['best']}")
        del heads, val_heads, backbones, tables
        torch.cuda.empty_cache() if device.type == "cuda" else None
    if args.skip_eval or args.limit:
        return
    evaluate(cfg, args, out, art, device)


if __name__ == "__main__":
    main()
