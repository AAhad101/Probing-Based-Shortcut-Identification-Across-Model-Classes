"""Score learned probes against fixed random probes at the same probe count.

    .venv/bin/python scripts/eval_learned.py --run results/learned/colour_generator_k64
    .venv/bin/python scripts/eval_learned.py --run ... --eval-zoo artifacts/zoo_test2 --eval-seeds 20 21 22 23

Probe sets compared (all k images): `learned` (<run>/probes.npy), `random_mix` (equal shares of
the tier-0 types) and each tier-0 type alone (`random_<type>`). Every model of the family --
all five kinds, so also the classical ones the probes were not trained on -- is probed through
the normal uint8 interface. Each head is fitted with its fixed hyperparameters
(results/final/chosen_hparams.json) on the training-seed models and scored on the evaluation
seeds, for the logp descriptor and the entropy control. Main rho grid only.

Default evaluation seeds are 16-19, the validation seeds of learn_probes.py: use those numbers
for development only. The clean test is seeds 20-23, trained into their own zoo root
(--eval-zoo); score them once. Refuses to overwrite earlier results unless --force.

Writes <out>/{results.csv, results.json, summary.md, predictions.csv}; default <out> =
<run>/eval_s<first>-<last>.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from shortcut_probe.data.build import DatasetBuilder
from shortcut_probe.detector import HEADS
from shortcut_probe.learned import compare_probe_sets, random_mix, select_runs
from shortcut_probe.probes import kinds_for, make_probes
from shortcut_probe.zoo.zoo import DEV_SEEDS, TEST_SEEDS, ZOO_RHOS


def fmt(v) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="output directory of scripts/learn_probes.py")
    p.add_argument("--zoo", default="artifacts/zoo", help="zoo root of the training-seed models")
    p.add_argument("--eval-zoo", default=None, help="zoo root of the evaluation-seed models (default: --zoo)")
    p.add_argument("--train-seeds", type=int, nargs="*", default=list(DEV_SEEDS))
    p.add_argument("--eval-seeds", type=int, nargs="*", default=list(TEST_SEEDS))
    p.add_argument("--hparams", default="results/final/chosen_hparams.json")
    p.add_argument("--rhos", type=float, nargs="*", default=list(ZOO_RHOS),
                   help="rho levels to use (default: the MNIST zoo grid; CIFAR: 0.6 0.8 0.9 0.95 0.98)")
    p.add_argument("--heads", nargs="*", default=list(HEADS), choices=list(HEADS))
    p.add_argument("--probe-seed", type=int, default=0, help="seed of the fixed random probe sets")
    p.add_argument("--out", default=None)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    family, learned = cfg["family"], np.load(run / "probes.npy")
    k = len(learned)
    out = Path(args.out or run / f"eval_s{min(args.eval_seeds)}-{max(args.eval_seeds)}")
    if (out / "results.csv").exists() and not args.force:
        raise SystemExit(f"{out}/results.csv exists: these seeds were already scored (use --force to redo)")
    hparams = json.loads(Path(args.hparams).read_text())["families"][family]

    builder = DatasetBuilder()
    sets = {"learned": learned, "random_mix": random_mix(family, k, builder, args.probe_seed)}
    sets.update({f"random_{kind}": make_probes(kind, family, k, builder, args.probe_seed)
                 for kind in kinds_for(family, (0,))})
    train_runs = select_runs(args.zoo, family, args.train_seeds, rhos=args.rhos)
    eval_runs = select_runs(args.eval_zoo or args.zoo, family, args.eval_seeds, rhos=args.rhos)
    if not train_runs or not eval_runs:
        raise SystemExit(f"{family}: {len(train_runs)} training and {len(eval_runs)} evaluation models found")
    print(f"{family}: k={k}, {len(train_runs)} training models (seeds {sorted(set(args.train_seeds))}), "
          f"{len(eval_runs)} evaluation models (seeds {sorted(set(args.eval_seeds))})", flush=True)
    rows, meta = compare_probe_sets(train_runs, eval_runs, sets, hparams, args.heads)

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "probes", "variant", "head", "k", "n_train", "n_test", "mapping_acc",
                    "reliance_spearman", "reliance_spearman_within_rho", "reliance_r2", "reliance_mae"])
        for r in rows:
            res = r["result"]
            w.writerow([family, r["probes"], r["variant"], r["head"], k, res["n_train"], res["n_test"],
                        res["mapping"]["acc"], res["reliance"]["spearman"], res["reliance"]["spearman_within_rho"],
                        res["reliance"]["r2"], res["reliance"]["mae"]])
    (out / "results.json").write_text(json.dumps(
        [{**{kk: v for kk, v in r.items() if kk != "result"},
          **{kk: v for kk, v in r["result"].items() if kk != "predictions"}} for r in rows], indent=1))
    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["probes", "variant", "head", "id", "kind", "rho", "seed", "mapping_true", "mapping_pred",
                    "reliance_true", "reliance_pred"])
        for r in rows:
            pred = r["result"]["predictions"]
            for i in range(len(meta["id"])):
                w.writerow([r["probes"], r["variant"], r["head"], meta["id"][i], meta["kind"][i], meta["rho"][i],
                            meta["seed"][i], meta["mapping_id"][i], pred["mapping"][i],
                            f"{meta['reliance'][i]:.4f}", f"{pred['reliance'][i]:.4f}"])

    kinds = list(rows[0]["result"]["mapping"]["acc_by_kind"])
    lines = [f"# Learned vs random probes — {family}, {cfg['variant']}, k = {k}", "",
             f"Probes learned on seeds {min(cfg['train_seeds'])}–{max(cfg['train_seeds'])} "
             f"({cfg['n_train']} differentiable models), stopped at epoch {cfg['best_epoch']} on seeds "
             f"{cfg['val_seeds']}. Heads fitted on seeds {min(args.train_seeds)}–{max(args.train_seeds)} "
             f"({rows[0]['result']['n_train']} models, all kinds) with fixed hyperparameters, scored on seeds "
             f"{sorted(set(args.eval_seeds))} ({rows[0]['result']['n_test']} models). Mapping chance = 0.25; "
             "within-ρ = mean reliance Spearman inside each ρ level.", "",
             "| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |", "|---|---|---|---|---|---|"]
    for r in rows:
        m, rel = r["result"]["mapping"], r["result"]["reliance"]
        lines.append(f"| {r['probes']} | {r['variant']} | {r['head']} | {fmt(m['acc'])} | {fmt(rel['spearman'])} | "
                     f"{fmt(rel['spearman_within_rho'])} |")
    lines += ["", "## By target kind (logp; mapping acc / reliance Spearman)", "",
              "| Probes | Head | " + " | ".join(kinds) + " |", "|---|---|" + "---|" * len(kinds)]
    for r in (r for r in rows if r["variant"] == "logp"):
        m, rel = r["result"]["mapping"], r["result"]["reliance"]
        lines.append(f"| {r['probes']} | {r['head']} | " + " | ".join(
            f"{fmt(m['acc_by_kind'][kk])} / {fmt(rel['spearman_by_kind'].get(kk))}" for kk in kinds) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
