"""Open-world shortcut identification by cue synthesis (post-hoc, dev seeds; openworld/inversion.py).

    .venv/bin/python scripts/invert_cues.py --family colour --mode free                 # tier 0
    .venv/bin/python scripts/invert_cues.py --family lsb --mode stamp --source direct   # tier 1, no prior
    .venv/bin/python scripts/invert_cues.py --family colour --shard 0 --nshards 4       # one GPU of four
    .venv/bin/python scripts/invert_cues.py --family colour --summarise                 # merge shards

For every differentiable zoo model (cnn, mlp, resnet_linear; lr/svm on raw pixels = LSB only), and for
every class c, synthesise inputs that make the model say c, read the cue off them (colour chroma or LSB
bits) and compare it with the 5 candidate cues (used only for scoring). Per model: the cue named for
each class (open-world: any of the 5^5 per-class answers), the best permutation, the closest of the 4
zoo mappings (closed-world, for comparison with the detectors), and a zero-training reliance score
(free: mean p(c) reached; stamp: share of other-class digits the synthesised stamp flips to c).

Default source: the learned-probe generator of results/learned/<family>_generator_k64/source.pt with
its weights frozen (prior), fresh latent codes. Dev seeds 0-3 by default; never the locked seeds.
Outputs: <out>/models[_shard<i>].csv, sims[_shard<i>].npz, examples.png, summary.md.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from shortcut_probe.data.build import DatasetBuilder
from shortcut_probe.data.config import PROJECT_ROOT
from shortcut_probe.learned import select_runs, to_diff
from shortcut_probe.openworld.inversion import MODES, SOURCES, InvertConfig, cue_similarity, invert
from shortcut_probe.openworld.readout import assign_cues, column_argmax, mapping_from_cues
from shortcut_probe.targets import load_target
from shortcut_probe.utils.device import default_device
from shortcut_probe.utils.seeding import derive_rng
from shortcut_probe.zoo.zoo import DEV_SEEDS, EXTRA_RHOS, ZOO_RHOS, is_test_seed

KEY_DIGITS = 80  # rng key: the clean validation digits the stamps are applied to
COLS = ["id", "kind", "mapping_id", "rho", "seed", "reliance", "true_cues", "pred_cues", "assigned_cues",
        "class_hits", "assign_hits", "mapping_pred", "sim_true", "sim_best_other", "p_target", "flip_rate", "seconds"]


def fmt(v) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def balanced_digits(builder: DatasetBuilder, n: int) -> tuple[np.ndarray, np.ndarray]:
    """n clean validation digits, as many per class as possible (rng key KEY_DIGITS)."""
    base = builder.base_for("val")
    rng = derive_rng(builder.cfg.seed, KEY_DIGITS)
    per = -(-n // builder.cfg.num_classes)
    idx = np.concatenate([rng.choice(np.flatnonzero(base.labels == c), size=per, replace=False)
                          for c in range(builder.cfg.num_classes)])
    idx = rng.permutation(idx)[:n]
    return base.images[idx], base.labels[idx]


def out_dir(args) -> Path:
    if args.out:
        return Path(args.out)
    return PROJECT_ROOT / "results" / "openworld" / "inversion" / f"{args.family}_{args.mode}_{args.source}"


def run(args) -> None:
    builder = DatasetBuilder()
    if any(is_test_seed(s) for s in args.seeds):
        raise SystemExit(f"seeds {args.seeds} include locked test seeds: dev seeds only")
    runs = select_runs(args.zoo, args.family, args.seeds, kinds=args.kinds, rhos=args.rhos)
    runs = runs[args.shard::args.nshards]
    if args.limit:
        runs = runs[: args.limit]
    device = torch.device(args.device) if args.device else default_device()
    gen_state = None
    if args.source != "direct":
        path = Path(args.generator or PROJECT_ROOT / "results" / "learned" / f"{args.family}_generator_k64" / "source.pt")
        gen_state = torch.load(path, map_location="cpu")
        print(f"generator prior: {path}", flush=True)
    cfg = InvertConfig(mode=args.mode, source=args.source, n_per_class=args.n_per_class, n_digits=args.n_digits,
                       steps=args.steps, lr=args.lr)
    digits = balanced_digits(builder, cfg.n_digits) if cfg.mode == "stamp" else None
    out = out_dir(args)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_shard{args.shard}" if args.nshards > 1 else ""
    mappings = np.asarray(builder.mappings)
    C = builder.cfg.num_classes
    rows, sims, ids, examples, skipped, start = [], [], [], {}, 0, time.perf_counter()
    print(f"{args.family}/{cfg.mode}/{cfg.source}: {len(runs)} models on {device} -> {out}", flush=True)
    for i, run_dir in enumerate(runs):
        t = time.perf_counter()
        rec = json.loads((run_dir / "metrics.json").read_text())
        s = rec["spec"]
        model = to_diff(load_target(run_dir / "model", device=device), device)
        if model is None:
            skipped += 1
            continue
        res = invert(model, args.family, C, cfg, digits, gen_state, device)
        sim = cue_similarity(res, args.family, cfg.mode, builder.palette, builder.lsb_patterns)
        true = mappings[int(s["mapping_id"])]
        pred, assigned = column_argmax(sim), assign_cues(sim)
        st = sim[true, np.arange(C)]
        other = np.array([np.max(np.delete(sim[:, c], true[c])) for c in range(C)])
        rows.append({"id": rec["id"], "kind": s["kind"], "mapping_id": int(s["mapping_id"]), "rho": float(s["rho"]),
                     "seed": int(s["seed"]), "reliance": float(rec["metrics"]["reliance"]),
                     "true_cues": "".join(map(str, true)), "pred_cues": "".join(map(str, pred)),
                     "assigned_cues": "".join(map(str, assigned)), "class_hits": int((pred == true).sum()),
                     "assign_hits": int((assigned == true).sum()),
                     "mapping_pred": int(mapping_from_cues(sim[None], mappings)[0]),
                     "sim_true": float(st.mean()), "sim_best_other": float(other.mean()),
                     "p_target": float(res["p_target"].mean()),
                     "flip_rate": float(res["flip_rate"].mean()) if "flip_rate" in res else float("nan"),
                     "seconds": time.perf_counter() - t})
        sims.append(sim)
        ids.append(rec["id"])
        key = (s["kind"], int(s["mapping_id"]))
        if key not in examples and float(s["rho"]) == max(args.rhos):
            examples[key] = res["patterns"] if cfg.mode == "stamp" else res["images"][:, 0]
        if (i + 1) % 20 == 0 or i + 1 == len(runs):
            el = time.perf_counter() - start
            print(f"  {i + 1}/{len(runs)} ({el / 60:.1f} min, ~{el / (i + 1) * (len(runs) - i - 1) / 60:.0f} min left; "
                  f"last {rows[-1]['id'] if rows else '-'}: {rows[-1]['class_hits'] if rows else '-'}/{C})", flush=True)
    with open(out / f"models{suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    np.savez_compressed(out / f"sims{suffix}.npz", sims=np.stack(sims) if sims else np.zeros((0, C, C)),
                        ids=np.asarray(ids), mappings=mappings)
    np.savez_compressed(out / f"examples{suffix}.npz", **{f"{k}_m{m}": v for (k, m), v in examples.items()})
    (out / f"config{suffix}.json").write_text(json.dumps({**vars(cfg), "family": args.family, "seeds": args.seeds,
                                                          "rhos": args.rhos, "skipped_non_diff": skipped,
                                                          "n_models": len(rows)}, indent=1))
    print(f"done: {len(rows)} models, {skipped} not differentiable (skipped)", flush=True)
    if args.nshards == 1:
        summarise(args)


def read_rows(out: Path) -> list[dict]:
    rows = []
    for path in sorted(out.glob("models*.csv")):
        with open(path) as f:
            rows += list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"no models*.csv in {out}")
    for r in rows:
        for k in ("mapping_id", "seed", "class_hits", "assign_hits", "mapping_pred"):
            r[k] = int(r[k])
        for k in ("rho", "reliance", "sim_true", "sim_best_other", "p_target", "flip_rate"):
            r[k] = float(r[k])
    return rows


def summarise(args) -> None:
    out = out_dir(args)
    rows = read_rows(out)
    C = len(rows[0]["true_cues"])
    kinds = [k for k in ("cnn", "mlp", "resnet_linear", "lr", "svm") if any(r["kind"] == k for r in rows)]
    rhos = sorted({r["rho"] for r in rows})
    main = [r for r in rows if r["rho"] not in EXTRA_RHOS]
    strength = "flip_rate" if args.mode == "stamp" else "p_target"
    sim_name = "cosine of chroma" if args.family == "colour" else "share of agreeing LSBs (0.5 = unrelated)"

    def acc(rs, key):
        return float(np.mean([r[key] for r in rs]) / C) if key.endswith("hits") else float(np.mean([r[key] for r in rs]))

    lines = [f"# Open-world cue synthesis — {args.family}, mode {args.mode}, source {args.source} (post-hoc, dev seeds)", "",
             f"{len(rows)} differentiable models (seeds {sorted({r['seed'] for r in rows})}). For each class the model is "
             "inverted (openworld/inversion.py); the cue read off the synthesised input is compared with the 5 candidate "
             f"cues ({sim_name}), which are used only for scoring. **per-class**: share of classes whose own best cue is "
             "the true one (chance 0.20; no assumption that cues are used once). **perm.**: same after the best "
             "one-cue-per-class assignment. **all 5**: every class right (per-class decoding; chance 0.0003). "
             "**mapping**: closest of the 4 zoo mappings (closed-world, chance 0.25). "
             f"Reliance score: {strength} (zero training).", "",
             "| kind | ρ | models | per-class | perm. | all 5 | mapping | sim true | sim best other | "
             f"{strength} | Spearman({strength}, reliance) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in kinds + ["all"]:
        for rho in rhos + ["main"]:
            rs = [r for r in (rows if rho != "main" else main) if (k == "all" or r["kind"] == k)
                  and (rho == "main" or r["rho"] == rho)]
            if not rs:
                continue
            lines.append(f"| {k} | {rho if rho == 'main' else f'{rho:g}'} | {len(rs)} | {fmt(acc(rs, 'class_hits'))} | "
                         f"{fmt(acc(rs, 'assign_hits'))} | {fmt(np.mean([r['class_hits'] == C for r in rs]))} | "
                         f"{fmt(np.mean([r['mapping_pred'] == r['mapping_id'] for r in rs]))} | "
                         f"{fmt(acc(rs, 'sim_true'))} | {fmt(acc(rs, 'sim_best_other'))} | {fmt(acc(rs, strength))} | "
                         f"{fmt(spearman([r[strength] for r in rs], [r['reliance'] for r in rs]))} |")
    within = []
    for k in kinds + ["all"]:
        rs = [r for r in main if k == "all" or r["kind"] == k]
        vals = [spearman([r[strength] for r in rs if r["rho"] == rho], [r["reliance"] for r in rs if r["rho"] == rho])
                for rho in sorted({r["rho"] for r in rs})]
        within.append(f"{k} {fmt(float(np.nanmean(vals)) if vals else float('nan'))}")
    lines += ["", f"Within-ρ Spearman({strength}, reliance), main grid: " + ", ".join(within) + "."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    _examples_figure(out, args)


def _examples_figure(out: Path, args) -> None:
    files = sorted(out.glob("examples*.npz"))
    ex = {}
    for f in files:
        with np.load(f) as z:
            ex.update({k: z[k] for k in z.files})
    if not ex:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    builder = DatasetBuilder()
    mappings = np.asarray(builder.mappings)
    keys = sorted(ex)
    C = builder.cfg.num_classes
    fig, axes = plt.subplots(len(keys), C + 1, figsize=(1.3 * (C + 1), 1.35 * len(keys)), facecolor="#fcfcfb")
    axes = np.atleast_2d(axes)
    for r, key in enumerate(keys):
        m = int(key.rsplit("_m", 1)[1])
        for c in range(C):
            img = ex[key][c]
            if args.family == "lsb":  # show the LSB plane, which is what carries the cue
                img = (img & 1) * 255
            axes[r, c].imshow(img.astype(np.uint8), interpolation="nearest")
            axes[r, c].set_title(f"class {c}: cue {mappings[m][c]}", fontsize=6)
        true = (builder.palette[mappings[m]] if args.family == "colour" else builder.lsb_patterns[mappings[m]] * 255)
        axes[r, C].imshow(np.concatenate(list(np.broadcast_to(true[:, None, None, :], (C, 6, 6, 3))
                                         if args.family == "colour" else true[:, :6, :6]), axis=1).astype(np.uint8),
                          interpolation="nearest")
        axes[r, C].set_title("true cues", fontsize=6)
        axes[r, 0].set_ylabel(key.rsplit("_m", 1)[0] + f" m{m}", fontsize=6)
        for a in axes[r]:
            a.set_xticks([])
            a.set_yticks([])
    fig.tight_layout()
    fig.savefig(out / "examples.png", dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", required=True, choices=["colour", "lsb"])
    p.add_argument("--mode", default="free", choices=list(MODES))
    p.add_argument("--source", default="generator", choices=list(SOURCES))
    p.add_argument("--generator", default=None, help="learned source.pt (default: <family>_generator_k64)")
    p.add_argument("--zoo", default=str(PROJECT_ROOT / "artifacts" / "zoo"))
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3])
    p.add_argument("--kinds", nargs="*", default=None)
    p.add_argument("--rhos", type=float, nargs="*", default=list(ZOO_RHOS) + list(EXTRA_RHOS))
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--n-per-class", type=int, default=8)
    p.add_argument("--n-digits", type=int, default=32)
    p.add_argument("--device", default=None)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--summarise", action="store_true", help="only merge shard outputs and write summary.md")
    args = p.parse_args()
    if not set(args.seeds) <= set(DEV_SEEDS):
        raise SystemExit("dev seeds 0-15 only")
    if args.summarise:
        summarise(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
