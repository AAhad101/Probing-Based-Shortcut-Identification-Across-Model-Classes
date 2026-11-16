"""Final evaluation of the meta-classifiers on the locked test seeds 16-19.

    .venv/bin/python scripts/final_eval.py --tune-only                       # step 1: dev seeds only
    .venv/bin/python scripts/final_eval.py --hparams results/final/chosen_hparams.json --score-test

Plan (decided 2026-10-31), per family (colour / lsb), main rho grid only (rho = 1.0 excluded):
1. Tune: for every head (lr, mlp, rf, mtl) its hyperparameters are chosen by leave-one-seed-out
   CV over the dev seeds 0-15, on the tier-0 probes with the logp descriptor (--tune-group,
   --tune-variant). Writes <out>/chosen_hparams.json. Never reads the test seeds' labels.
2. Score (--score-test, once): for every probe group in --groups (tiers: tier0, tier1, tier2)
   x variant (logp, centred, entropy) x head, the head is refitted with its fixed tier-0/logp
   hyperparameters on all dev models (only the input size follows the features) and predicts
   the test models. Writes <out>/{results.csv, results.json, summary.md, predictions_<family>.csv}.
   Refuses to overwrite earlier test results unless --force.

Descriptors are read from the cache filled by detect.py (no probing here).
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from shortcut_probe.detector import HEADS
from shortcut_probe.detector.final import score_setting, tune_heads
from shortcut_probe.probes import VARIANTS, featurize, group_kinds, kinds_for, load_descriptors, load_groups
from shortcut_probe.zoo.zoo import DEV_SEEDS, EXTRA_RHOS, TEST_SEEDS, is_test_seed


def load_family(cache: Path, family: str) -> tuple[dict, dict]:
    if not cache.exists():
        raise SystemExit(f"{family}: no descriptor cache at {cache}; run scripts/detect.py --descriptors-only first")
    logp, meta, info = load_descriptors(cache)
    if info.get("kinds") != kinds_for(family):
        raise SystemExit(f"{family}: {cache} was built for probe types {info.get('kinds')}, "
                         f"expected {kinds_for(family)}; refill it with detect.py --descriptors-only")
    return logp, meta


def features(logp: dict, kinds: list[str], variant: str, mask: np.ndarray) -> np.ndarray:
    return np.concatenate([featurize(logp[kind][mask], variant) for kind in kinds], axis=1)


def fmt(v) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def write_outputs(rows: list[dict], metas: dict, hparams: dict, out: Path, args) -> None:
    cols = ["family", "probes", "variant", "head", "n_train", "n_test", "n_features", "mapping_acc",
            "reliance_spearman", "reliance_spearman_within_rho", "reliance_r2", "reliance_mae", "reliance_pearson"]
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            res = r["result"]
            w.writerow([r["family"], r["probes"], r["variant"], r["head"], res["n_train"], res["n_test"],
                        res["n_features"], res["mapping"]["acc"], res["reliance"]["spearman"],
                        res["reliance"]["spearman_within_rho"], res["reliance"]["r2"], res["reliance"]["mae"],
                        res["reliance"]["pearson"]])
    slim = [{**{k: v for k, v in r.items() if k != "result"},
             **{k: v for k, v in r["result"].items() if k != "predictions"}} for r in rows]
    (out / "results.json").write_text(json.dumps(slim, indent=1))

    for family in sorted({r["family"] for r in rows}):
        meta = metas[family]
        with open(out / f"predictions_{family}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["probes", "variant", "head", "id", "kind", "rho", "seed", "mapping_true", "mapping_pred",
                        "reliance_true", "reliance_pred"])
            for r in (r for r in rows if r["family"] == family):
                pred = r["result"]["predictions"]
                for i in range(len(meta["id"])):
                    w.writerow([r["probes"], r["variant"], r["head"], meta["id"][i], meta["kind"][i], meta["rho"][i],
                                meta["seed"][i], meta["mapping_id"][i], pred["mapping"][i],
                                f"{meta['reliance'][i]:.4f}", f"{pred['reliance'][i]:.4f}"])

    lines = [f"# Final evaluation — locked test seeds {list(TEST_SEEDS)}", "",
             f"Hyperparameters per head chosen by leave-one-seed-out CV on dev seeds {hparams['dev_seeds']} "
             f"with {hparams['tune_group']} probes / {hparams['tune_variant']} descriptor, then fixed; every setting "
             "is refitted on all dev models and scored once on the test models (main ρ grid, ρ = 1.0 excluded). "
             "Mapping chance = 0.25. Reliance = acc A − acc B; *within-ρ* = mean Spearman inside each ρ level. "
             f"Run {datetime.now():%Y-%m-%d %H:%M}.", ""]
    for family in sorted({r["family"] for r in rows}):
        fam = [r for r in rows if r["family"] == family]
        lines += [f"## {family} ({fam[0]['result']['n_train']} dev → {fam[0]['result']['n_test']} test models)", "",
                  "Chosen hyperparameters:", "", "| Head | Mapping | Reliance |", "|---|---|---|"]
        for head, hp in hparams["families"][family].items():
            lines.append(f"| {head} | {hp['mapping']} | {hp['reliance']} |")
        lines += ["", "| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in fam:
            m, rel = r["result"]["mapping"], r["result"]["reliance"]
            lines.append(f"| {r['probes']} | {r['variant']} | {r['head']} | {fmt(m['acc'])} | {fmt(rel['spearman'])} | "
                         f"{fmt(rel['spearman_within_rho'])} | {fmt(rel['r2'])} | {fmt(rel['mae'])} |")
        kinds = list(fam[0]["result"]["mapping"]["acc_by_kind"])
        lines += ["", f"### {family} — by target kind (logp; mapping acc / reliance Spearman)", "",
                  "| Probes | Head | " + " | ".join(kinds) + " |", "|---|---|" + "---|" * len(kinds)]
        for r in (r for r in fam if r["variant"] == "logp"):
            m, rel = r["result"]["mapping"], r["result"]["reliance"]
            cells = [f"{fmt(m['acc_by_kind'][k])} / {fmt(rel['spearman_by_kind'].get(k))}" for k in kinds]
            lines.append(f"| {r['probes']} | {r['head']} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results/final")
    p.add_argument("--cache", default="artifacts/detector", help="descriptor cache directory (from detect.py)")
    p.add_argument("--k", type=int, default=64, help="probes per probe kind")
    p.add_argument("--probe-seed", type=int, default=0)
    p.add_argument("--families", nargs="*", default=["colour", "lsb"])
    p.add_argument("--heads", nargs="*", default=list(HEADS), choices=list(HEADS))
    p.add_argument("--groups", default="tiers", help="probe groups scored on the test seeds")
    p.add_argument("--tune-group", default="tier0", help="group (in --groups) used for tuning")
    p.add_argument("--tune-variant", default="logp", choices=list(VARIANTS))
    p.add_argument("--hparams", help="chosen_hparams.json from an earlier --tune-only run (skips tuning)")
    p.add_argument("--tune-only", action="store_true", help="tune on the dev seeds, write chosen_hparams.json, stop")
    p.add_argument("--score-test", action="store_true", help="score the locked test seeds (do this once)")
    p.add_argument("--force", action="store_true", help="overwrite earlier test results in --out")
    p.add_argument("--jobs", type=int, default=-1, help="parallel jobs (-1 = all CPUs)")
    args = p.parse_args()
    if args.tune_only == args.score_test:
        raise SystemExit("pass exactly one of --tune-only (dev seeds only) or --score-test (locked test seeds)")
    out = Path(args.out)
    if args.score_test and (out / "results.csv").exists() and not args.force:
        raise SystemExit(f"{out}/results.csv exists: the test seeds were already scored (use --force to redo)")
    out.mkdir(parents=True, exist_ok=True)

    spec = load_groups(args.groups)
    if args.tune_group not in spec["groups"]:
        raise SystemExit(f"--tune-group {args.tune_group!r} is not a group of {args.groups}")
    if args.hparams:
        hparams = json.loads(Path(args.hparams).read_text())
        if (hparams["tune_group"], hparams["tune_variant"]) != (args.tune_group, args.tune_variant):
            raise SystemExit(f"{args.hparams} was tuned on {hparams['tune_group']}/{hparams['tune_variant']}")
    else:
        hparams = {"tune_group": args.tune_group, "tune_variant": args.tune_variant, "k": args.k,
                   "dev_seeds": list(DEV_SEEDS), "families": {}}

    data = {}
    for family in args.families:
        logp, meta = load_family(Path(args.cache) / f"descriptors_{family}_k{args.k}_s{args.probe_seed}.npz", family)
        grid = ~np.isin(meta["rho"], EXTRA_RHOS)
        dev, test = grid & ~is_test_seed(meta["seed"]), grid & is_test_seed(meta["seed"])
        print(f"{family}: {int(dev.sum())} dev models (seeds {sorted(set(meta['seed'][dev].tolist()))}), "
              f"{int(test.sum())} test models", flush=True)
        data[family] = (logp, meta, dev, test)
        if not args.hparams:  # the dev seeds actually present (0-15 for MNIST, 0-7 for CIFAR)
            hparams["dev_seeds"] = sorted(set(meta["seed"][dev].astype(int).tolist()))
        if family not in hparams["families"]:
            if args.hparams:
                raise SystemExit(f"{args.hparams} has no hyperparameters for {family}")
            meta_dev = {k: v[dev] for k, v in meta.items()}
            x = features(logp, group_kinds(spec["groups"][args.tune_group], family), args.tune_variant, dev)
            print(f"{family}: tuning on {args.tune_group}/{args.tune_variant} ({x.shape[1]} features), "
                  "leave-one-seed-out", flush=True)
            hparams["families"][family] = tune_heads(x, meta_dev, args.heads, n_jobs=args.jobs)
            (out / "chosen_hparams.json").write_text(json.dumps(hparams, indent=1))
    if args.tune_only:
        print(f"\nhyperparameters written to {out / 'chosen_hparams.json'} (test seeds not touched)")
        return

    rows, jobs, metas = [], [], {}
    for family, (logp, meta, dev, test) in data.items():
        if not test.any():
            raise SystemExit(f"{family}: no test-seed models in the cache")
        meta_dev, meta_test = ({k: v[m] for k, v in meta.items()} for m in (dev, test))
        metas[family] = meta_test
        for group, gspec in spec["groups"].items():
            kinds = group_kinds(gspec, family)
            if not kinds:
                continue
            for variant in VARIANTS:
                x_dev, x_test = features(logp, kinds, variant, dev), features(logp, kinds, variant, test)
                for head in args.heads:
                    rows.append({"family": family, "probes": group, "variant": variant, "head": head,
                                 "hparams": hparams["families"][family][head]})
                    jobs.append(delayed(score_setting)(x_dev, meta_dev, x_test, meta_test, head, rows[-1]["hparams"]))
    print(f"scoring {len(jobs)} settings on the test seeds", flush=True)
    for row, res in zip(rows, Parallel(n_jobs=args.jobs)(jobs)):
        row["result"] = res
        m, r = res["mapping"], res["reliance"]
        print(f"  {row['family']:6} {row['probes']:6} {row['variant']:8} {row['head']:3}  mapping acc {m['acc']:.3f}  "
              f"reliance spearman {r['spearman']:.3f} (within-rho {r['spearman_within_rho']:.3f})", flush=True)
    write_outputs(rows, metas, hparams, out, args)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
