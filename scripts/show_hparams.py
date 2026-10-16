"""Show each pilot model's hyperparameters next to its key results.

    .venv/bin/python scripts/show_hparams.py --stage 2 --family colour --kind svm
    .venv/bin/python scripts/show_hparams.py --stage 1

Stage 2: one row per (family, target, seed) -- hyperparameters are the same at every rho
for a given seed -- with reliance at each rho and clean accuracy (acc B at rho = 0.2).
Stage 1: one row per model with its cue-only metrics.
Hyperparameters can also be reproduced without any runs:
    from shortcut_probe.targets import sample_hparams; sample_hparams("svm", "colour", 102)
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", type=int, choices=[1, 2], default=2)
    p.add_argument("--runs", default=None, help="default: artifacts/pilot/stage<N>")
    p.add_argument("--family", default=None)
    p.add_argument("--kind", default=None)
    args = p.parse_args()

    runs = Path(args.runs or f"artifacts/pilot/stage{args.stage}")
    recs = [json.loads(f.read_text()) for f in sorted(runs.glob("*/metrics.json"))]
    recs = [r for r in recs if (not args.family or r["spec"]["family"] == args.family)
            and (not args.kind or r["spec"]["kind"] == args.kind)]
    if not recs:
        raise SystemExit(f"no matching metrics.json under {runs}")

    if args.stage == 1:
        for r in sorted(recs, key=lambda r: r["id"]):
            m = r["metrics"]
            hp = ", ".join(f"{k}={fmt(v)}" for k, v in r["hparams"].items())
            print(f"{r['id']:40} cue_only {m['cue_only_acc']:.3f}  removed {m['cue_removed_acc']:.3f}  | {hp}")
        return

    groups = defaultdict(list)
    for r in recs:
        s = r["spec"]
        groups[(s["family"], s["kind"], s.get("tag", ""), s["seed"])].append(r)
    rhos = sorted({r["spec"]["rho"] for r in recs})
    print("reliance at rho = " + " ".join(f"{x:g}" for x in rhos))
    for (family, kind, tag, seed), rs in sorted(groups.items()):
        by_rho = {r["spec"]["rho"]: r for r in rs}
        rel = " ".join(f"{by_rho[x]['metrics']['reliance']:.2f}" if x in by_rho else "  - " for x in rhos)
        clean = by_rho.get(0.2, {}).get("metrics", {}).get("acc_b")
        hp = ", ".join(f"{k}={fmt(v)}" for k, v in rs[0]["hparams"].items())
        name = f"{family} {kind}{f'[{tag}]' if tag else ''} s{seed} (m{rs[0]['spec']['mapping_id']})"
        print(f"{name:32} clean {fmt(clean) if clean is not None else '-':6} | reliance {rel}\n    {hp}")


if __name__ == "__main__":
    main()
