"""CelebA step 6: meta-classifiers on the CelebA zoo (same heads and protocol as the MNIST final evaluation).

    .venv/bin/python scripts/celeba/meta.py --build                 # gather descriptors from the zoo
    .venv/bin/python scripts/celeba/meta.py --dev                   # optional: leave-one-seed-out CV, dev seeds only
    .venv/bin/python scripts/celeba/meta.py --tune                  # choose hparams on dev seeds (tier0 / logp)
    .venv/bin/python scripts/celeba/meta.py --score-test            # LOCKED test seeds, once

Protocol (as decided for MNIST on 2026-10-31): main rho grid only (extra_rhos excluded); per head
(lr, mlp, rf, mtl) the hyperparameters are chosen by leave-one-seed-out CV over the dev seeds on the
tier-0 probes with the logp descriptor; then every probe group x variant (logp, centred, entropy) x
head is refitted on all dev models with those fixed hyperparameters and scores the test-seed models
once. --score-test refuses to run twice unless --force.

Outputs under <results_dir>/meta/: chosen_hparams.json, dev/{summary.md,results.json},
test/{summary.md,results.csv,results.json,predictions.csv}. Mapping chance = 1/num_mappings;
"attribute acc" counts a prediction right when it names the planted attribute (either direction).
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from shortcut_probe.celeba import descriptors
from shortcut_probe.celeba.config import load_config
from shortcut_probe.celeba.zoo import part_root
from shortcut_probe.detector import HEADS
from shortcut_probe.detector.final import score_setting, tune_heads
from shortcut_probe.detector.meta import evaluate_detector
from shortcut_probe.probes.descriptor import VARIANTS, featurize


def desc_path(cfg) -> Path:
    return cfg.out_dir / "descriptors" / f"descriptors_k{cfg.probe_k}_s{cfg.seed}.npz"


def fmt(v) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def features(logp: dict, kinds: list[str], variant: str, mask: np.ndarray) -> np.ndarray:
    return np.concatenate([featurize(logp[k][mask], variant) for k in kinds], axis=1)


def attribute_acc(y_map: np.ndarray, pred: np.ndarray) -> float:
    return float((np.asarray(pred).astype(int) // 2 == np.asarray(y_map).astype(int) // 2).mean())


def load_data(cfg, exclude_kinds):
    path = desc_path(cfg)
    if not path.exists():
        raise SystemExit(f"{path} missing: run with --build first")
    logp, meta, info = descriptors.load(path)
    if info.get("probe_kinds") != cfg.probe_kinds:
        raise SystemExit(f"{path} was built for probe types {info.get('probe_kinds')}, config has {cfg.probe_kinds}")
    keep = ~np.isin(meta["rho"].astype(float), list(cfg.extra_rhos)) & ~np.isin(meta["kind"], exclude_kinds)
    dev = keep & np.isin(meta["seed"].astype(int), list(cfg.dev_seeds))
    test = keep & np.isin(meta["seed"].astype(int), list(cfg.test_seeds))
    return logp, meta, dev, test


def sub(meta: dict, mask: np.ndarray) -> dict:
    return {k: v[mask] for k, v in meta.items()}


def write_summary(path: Path, title: str, intro: str, rows: list[dict], meta: dict, chance: float) -> None:
    lines = [f"# {title}", "", intro, "",
             "| probes | variant | head | mapping acc | attribute acc | reliance Spearman | within-ρ | R² | MAE |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        m, rel = r["result"]["mapping"], r["result"]["reliance"]
        lines.append(f"| {r['probes']} | {r['variant']} | {r['head']} | {fmt(m['acc'])} | {fmt(r['attribute_acc'])} | "
                     f"{fmt(rel['spearman'])} | {fmt(rel['spearman_within_rho'])} | {fmt(rel['r2'])} | {fmt(rel['mae'])} |")
    kinds = sorted(set(meta["kind"].tolist()))
    lines += ["", "## By model kind (logp; mapping acc / reliance Spearman)", "",
              "| probes | head | " + " | ".join(kinds) + " |", "|---|---|" + "---|" * len(kinds)]
    for r in (r for r in rows if r["variant"] == "logp"):
        m, rel = r["result"]["mapping"], r["result"]["reliance"]
        cells = [f"{fmt(m['acc_by_kind'].get(k))} / {fmt(rel['spearman_by_kind'].get(k))}" for k in kinds]
        lines.append(f"| {r['probes']} | {r['head']} | " + " | ".join(cells) + " |")
    rho_only = spearmanr(meta["rho"].astype(float), meta["reliance"].astype(float)).statistic
    lines += ["", f"Baselines: mapping chance {chance:.3f}; ρ-only oracle reliance Spearman {rho_only:.3f} "
              "(the detector never sees ρ)."]
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def slim(rows):
    return [{**{k: v for k, v in r.items() if k != "result"},
             **{k: v for k, v in r["result"].items() if k != "predictions"}} for r in rows]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--build", action="store_true")
    p.add_argument("--rebuild", action="store_true", help="rebuild descriptors even if the file exists")
    p.add_argument("--dev", action="store_true")
    p.add_argument("--tune", action="store_true")
    p.add_argument("--score-test", action="store_true")
    p.add_argument("--force", action="store_true", help="re-score the test seeds (only if you must)")
    p.add_argument("--heads", nargs="*", default=list(HEADS), choices=list(HEADS))
    p.add_argument("--dev-heads", nargs="*", default=["lr", "mlp"], choices=list(HEADS),
                   help="heads for --dev (rf/mtl are slow under nested CV)")
    p.add_argument("--tune-group", default="tier0")
    p.add_argument("--tune-variant", default="logp", choices=list(VARIANTS))
    p.add_argument("--exclude-kinds", nargs="*", default=[], help="model kinds left out of the detector")
    p.add_argument("--jobs", type=int, default=-1)
    args = p.parse_args()
    cfg = load_config(args.config)
    out = cfg.results_dir / "meta"
    out.mkdir(parents=True, exist_ok=True)
    chance = 1 / cfg.num_mappings

    if args.build or args.rebuild:
        path = desc_path(cfg)
        if path.exists() and not args.rebuild:
            print(f"{path} exists (use --rebuild after adding models)")
        else:
            roots = [r for r in (part_root(cfg, "heads"), part_root(cfg, "finetune")) if r.exists()]
            logp, meta = descriptors.collect(roots, cfg.probe_kinds)
            descriptors.save(path, logp, meta, {"probe_kinds": cfg.probe_kinds, "k": cfg.probe_k, "seed": cfg.seed,
                                                "target": cfg.target, "attributes": list(cfg.attributes)})
            print(f"descriptors -> {path}")

    if not (args.dev or args.tune or args.score_test):
        return
    logp, meta, dev, test = load_data(cfg, args.exclude_kinds)
    print(f"{int(dev.sum())} dev models (seeds {sorted(set(meta['seed'][dev].astype(int).tolist()))}), "
          f"{int(test.sum())} test models; kinds {sorted(set(meta['kind'][dev].tolist()))}", flush=True)
    groups = cfg.probe_groups

    if args.dev:
        meta_dev = sub(meta, dev)
        meta_dev["mapping_id"] = meta_dev["mapping_id"].astype(int)
        rows = []
        for group, kinds in groups.items():
            for variant in VARIANTS:
                x = features(logp, kinds, variant, dev)
                for head in args.dev_heads:
                    print(f"dev CV: {group} / {variant} / {head} ({x.shape[1]} features)", flush=True)
                    res = evaluate_detector(x, meta_dev, head, n_jobs=args.jobs)
                    rows.append({"probes": group, "variant": variant, "head": head, "result": res,
                                 "attribute_acc": attribute_acc(meta_dev["mapping_id"], res["predictions"]["mapping"])})
        (out / "dev").mkdir(exist_ok=True)
        (out / "dev" / "results.json").write_text(json.dumps(slim(rows), indent=1, default=float))
        write_summary(out / "dev" / "summary.md", "CelebA detector — dev cross-validation (leave-one-seed-out)",
                      f"Dev seeds only, main ρ grid. Run {datetime.now():%Y-%m-%d %H:%M}.", rows, meta_dev, chance)

    hp_path = out / "chosen_hparams.json"
    if args.tune:
        if args.tune_group not in groups:
            raise SystemExit(f"--tune-group {args.tune_group!r} not in {list(groups)}")
        meta_dev = sub(meta, dev)
        x = features(logp, groups[args.tune_group], args.tune_variant, dev)
        print(f"tuning on {args.tune_group}/{args.tune_variant} ({x.shape[1]} features), leave-one-seed-out", flush=True)
        hp = {"tune_group": args.tune_group, "tune_variant": args.tune_variant,
              "dev_seeds": sorted(set(meta_dev["seed"].astype(int).tolist())), "exclude_kinds": args.exclude_kinds,
              "heads": tune_heads(x, meta_dev, args.heads, n_jobs=args.jobs)}
        hp_path.write_text(json.dumps(hp, indent=1))
        print(f"hyperparameters -> {hp_path} (test seeds not touched)")

    if args.score_test:
        test_out = out / "test"
        if (test_out / "results.csv").exists() and not args.force:
            raise SystemExit(f"{test_out}/results.csv exists: the CelebA test seeds were already scored (--force to redo)")
        if not hp_path.exists():
            raise SystemExit(f"{hp_path} missing: run --tune first")
        hp = json.loads(hp_path.read_text())
        if hp.get("exclude_kinds", []) != args.exclude_kinds:
            raise SystemExit(f"hyperparameters were tuned with --exclude-kinds {hp.get('exclude_kinds')}")
        if not test.any():
            raise SystemExit("no test-seed models in the descriptors")
        test_out.mkdir(exist_ok=True)
        meta_dev, meta_test = sub(meta, dev), sub(meta, test)
        rows, jobs = [], []
        for group, kinds in groups.items():
            for variant in VARIANTS:
                x_dev, x_test = features(logp, kinds, variant, dev), features(logp, kinds, variant, test)
                for head in args.heads:
                    rows.append({"probes": group, "variant": variant, "head": head, "hparams": hp["heads"][head]})
                    jobs.append(delayed(score_setting)(x_dev, meta_dev, x_test, meta_test, head, hp["heads"][head]))
        print(f"scoring {len(jobs)} settings on the locked test seeds", flush=True)
        for row, res in zip(rows, Parallel(n_jobs=args.jobs)(jobs)):
            row["result"] = res
            row["attribute_acc"] = attribute_acc(meta_test["mapping_id"], res["predictions"]["mapping"])
        with open(test_out / "results.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["probes", "variant", "head", "n_train", "n_test", "n_features", "mapping_acc", "attribute_acc",
                        "reliance_spearman", "reliance_spearman_within_rho", "reliance_r2", "reliance_mae"])
            for r in rows:
                res = r["result"]
                w.writerow([r["probes"], r["variant"], r["head"], res["n_train"], res["n_test"], res["n_features"],
                            res["mapping"]["acc"], r["attribute_acc"], res["reliance"]["spearman"],
                            res["reliance"]["spearman_within_rho"], res["reliance"]["r2"], res["reliance"]["mae"]])
        with open(test_out / "predictions.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["probes", "variant", "head", "id", "kind", "rho", "seed", "mapping_true", "mapping_pred",
                        "reliance_true", "reliance_pred"])
            for r in rows:
                pred = r["result"]["predictions"]
                for i in range(len(meta_test["id"])):
                    w.writerow([r["probes"], r["variant"], r["head"], meta_test["id"][i], meta_test["kind"][i],
                                meta_test["rho"][i], meta_test["seed"][i], meta_test["mapping_id"][i],
                                pred["mapping"][i], f"{meta_test['reliance'][i]:.4f}", f"{pred['reliance'][i]:.4f}"])
        (test_out / "results.json").write_text(json.dumps(slim(rows), indent=1, default=float))
        write_summary(test_out / "summary.md", f"CelebA detector — locked test seeds {list(cfg.test_seeds)}",
                      f"Hyperparameters tuned on dev seeds ({hp['tune_group']}/{hp['tune_variant']}), fixed, refitted on "
                      f"all {int(dev.sum())} dev models, scored once on {int(test.sum())} test models. "
                      f"Run {datetime.now():%Y-%m-%d %H:%M}.", rows, meta_test, chance)


if __name__ == "__main__":
    main()
