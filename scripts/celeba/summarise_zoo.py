"""Summarise a CelebA zoo part: reliance / balanced accuracy / worst-group accuracy vs rho per kind,
and how many of the expected models are finished.

    .venv/bin/python scripts/celeba/summarise_zoo.py --part pilot      # -> results/celeba/pilot/
    .venv/bin/python scripts/celeba/summarise_zoo.py --part heads
    .venv/bin/python scripts/celeba/summarise_zoo.py --part finetune --check   # exit 1 if incomplete

Writes <results_dir>/<part>/{summary.md, runs.csv}. Reads only metrics.json (no detector, no test-seed
detector results), so it is safe to run at any time. Reliance max = 0.5.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from shortcut_probe.celeba.config import load_config
from shortcut_probe.celeba.splits import mappings
from shortcut_probe.celeba.zoo import is_done, part_root, zoo_specs

COLS = ("reliance", "acc_b", "worst_group", "acc_a", "acc_test", "cue_follow")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--part", required=True, choices=["heads", "pilot", "finetune", "ood"])
    p.add_argument("--root", default=None)
    p.add_argument("--check", action="store_true", help="exit 1 unless every expected model is finished")
    args = p.parse_args()
    cfg = load_config(args.config)
    root = Path(args.root) if args.root else part_root(cfg, args.part)
    specs = zoo_specs(cfg, args.part)
    finished = [s for s in specs if is_done(s, root)]
    failed = [s for s in specs if not is_done(s, root) and (root / s.id / "error.txt").exists()]
    out = cfg.results_dir / args.part
    out.mkdir(parents=True, exist_ok=True)

    recs = [json.loads((root / s.id / "metrics.json").read_text()) for s in finished]
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "mapping_id", "attribute", "direction", "rho", "seed", *COLS, "val_acc"])
        for r in recs:
            s, m = r["spec"], r["metrics"]
            w.writerow([r["id"], s["kind"], s["mapping_id"], s["attribute"], s["direction"], s["rho"], s["seed"],
                        *(f"{m[c]:.4f}" for c in COLS), r["train"].get("val_acc", r["train"].get("best_val_acc"))])

    rhos = sorted({float(r["spec"]["rho"]) for r in recs})
    kinds = sorted({r["spec"]["kind"] for r in recs})
    cell = defaultdict(list)
    for r in recs:
        cell[(r["spec"]["kind"], float(r["spec"]["rho"]))].append(r["metrics"])
    lines = [f"# CelebA {args.part}: {len(finished)} / {len(specs)} models finished ({len(failed)} failed)", "",
             f"Target {cfg.target}; mappings: {', '.join(m.name for m in mappings(cfg))}. "
             "Reliance = acc A − acc B (max 0.5); mean ± sd over mappings and seeds.", ""]
    for metric in ("reliance", "acc_b", "worst_group"):
        lines += [f"## {metric} vs ρ", "", "| kind | " + " | ".join(f"{r:g}" for r in rhos) + " |",
                  "|---|" + "---|" * len(rhos)]
        for k in kinds:
            vals = []
            for r in rhos:
                v = np.array([m[metric] for m in cell.get((k, r), [])])
                vals.append(f"{v.mean():.3f} ± {v.std():.3f}" if len(v) else "–")
            lines.append(f"| {k} | " + " | ".join(vals) + " |")
        lines.append("")
    lines += ["## reliance vs ρ by planted attribute (all kinds)", "",
              "| attribute | " + " | ".join(f"{r:g}" for r in rhos) + " |", "|---|" + "---|" * len(rhos)]
    for a in cfg.attributes:
        row = []
        for r in rhos:
            v = np.array([x["metrics"]["reliance"] for x in recs
                          if x["spec"]["attribute"] == a and float(x["spec"]["rho"]) == r])
            row.append(f"{v.mean():.3f}" if len(v) else "–")
        lines.append(f"| {a} | " + " | ".join(row) + " |")
    if failed:
        lines += ["", f"Failed (see error.txt): {', '.join(s.id for s in failed[:20])}"]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if args.check and len(finished) < len(specs):
        print(f"incomplete: {len(specs) - len(finished)} models missing", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
