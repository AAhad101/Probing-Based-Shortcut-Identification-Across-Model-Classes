"""Choose the CelebA zoo rho grid from the pilot, with the rule used for the MNIST grid (progress.md,
"Stage 2 top-up", 2026-10-17):

  every k-value grid drawn from the pilot's tested rho values (the extra level 1.0 excluded: the zoo
  always trains it separately) is scored by how evenly the pilot reliance values of all models at
  those rho values spread over [0, R] in 8 equal bins; evenness = normalised Shannon entropy of the
  bin counts (1.0 = perfectly even). Kinds whose mean reliance stays below `--flat` even at the
  highest tested rho are excluded (MNIST: ResNet on LSB), because no grid can move them.

R is the reachable maximum: the largest per-kind mean reliance at rho = 1.0 (on MNIST this was
~0.8, the theoretical maximum; on CelebA the theoretical maximum is 0.5).

    .venv/bin/python scripts/celeba/choose_rho_grid.py                    # print the ranking
    .venv/bin/python scripts/celeba/choose_rho_grid.py --write-config     # also set rho_grid in the config

Writes <results_dir>/pilot/rho_grid.md. Reads only the pilot's runs.csv (pilot seeds, never zoo seeds).
"""

import argparse
import csv
import itertools
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from shortcut_probe.celeba.config import PROJECT_ROOT, load_config

BINS = 8


def evenness(values: np.ndarray, top: float, bins: int = BINS) -> tuple[float, np.ndarray]:
    counts, _ = np.histogram(np.clip(values, 0, top), bins=bins, range=(0, top))
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum() / np.log(bins)), counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--k", type=int, default=5, help="grid size (default 5, as on MNIST and CIFAR)")
    ap.add_argument("--flat", type=float, default=0.02, help="exclude kinds below this mean reliance at top rho")
    ap.add_argument("--write-config", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rows = list(csv.DictReader(open(cfg.results_dir / "pilot" / "runs.csv")))
    rel = defaultdict(list)  # (kind, rho) -> reliance values
    for r in rows:
        rel[(r["kind"], float(r["rho"]))].append(float(r["reliance"]))
    kinds = sorted({k for k, _ in rel})
    rhos = sorted({rho for _, rho in rel})
    extra = set(cfg.extra_rhos)
    cands = [r for r in rhos if r not in extra]
    top_rho = max(cands)
    flat = [k for k in kinds if np.mean(rel[(k, top_rho)]) < args.flat]
    used = [k for k in kinds if k not in flat]
    R = max(np.mean(rel[(k, 1.0)]) for k in used) if 1.0 in rhos else max(np.mean(rel[(k, top_rho)]) for k in used)

    scored = []
    for grid in itertools.combinations(cands, args.k):
        vals = np.concatenate([rel[(k, r)] for k in used for r in grid])
        e, counts = evenness(vals, R)
        scored.append((e, grid, counts))
    scored.sort(key=lambda t: -t[0])
    best = scored[0]

    edges = np.linspace(0, R, BINS + 1)
    lines = ["# CelebA ρ grid from the pilot", "",
             f"Rule (as for MNIST, 2026-10-17): all {args.k}-value grids from the tested ρ "
             f"{[f'{r:g}' for r in cands]} (1.0 is the separate extra level), scored by the normalised entropy "
             f"of the pilot reliance values over {BINS} equal bins on [0, R], R = {R:.3f} (largest per-kind mean "
             f"reliance at ρ = 1.0). {len(used)} kinds used"
             + (f"; excluded as flat (mean reliance < {args.flat} at ρ {top_rho:g}): {', '.join(flat)}" if flat else "")
             + f". {len(rows)} pilot models.", "",
             "## Mean reliance per kind (pilot seeds)", "",
             "| kind | " + " | ".join(f"{r:g}" for r in rhos) + " |", "|---|" + "---|" * len(rhos)]
    for k in kinds:
        lines.append(f"| {k} | " + " | ".join(f"{np.mean(rel[(k, r)]):.3f}" for r in rhos) + " |")
    lines += ["", f"## Top grids (bins of {R / BINS:.3f}: " + ", ".join(f"{a:.2f}" for a in edges[:-1]) + " …)", "",
              "| evenness | grid | models per bin |", "|---|---|---|"]
    for e, g, c in scored[:10]:
        lines.append(f"| {e:.3f} | {{{', '.join(f'{r:g}' for r in g)}}} | {' '.join(map(str, c))} |")
    cur = tuple(sorted(cfg.rho_grid))
    for e, g, c in scored:
        if g == cur:
            lines.append(f"| {e:.3f} | {{{', '.join(f'{r:g}' for r in g)}}} (config before) | {' '.join(map(str, c))} |")
    lines += ["", f"**Chosen: {{{', '.join(f'{r:g}' for r in best[1])}}}** + extra {sorted(extra)} "
              f"(evenness {best[0]:.3f})."]
    out = cfg.results_dir / "pilot" / "rho_grid.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    if args.write_config:
        path = Path(args.config) if args.config else PROJECT_ROOT / "configs" / "celeba.yaml"
        text = path.read_text()
        new = f"rho_grid: [{', '.join(f'{r:g}' for r in best[1])}]"
        text, n = re.subn(r"^rho_grid: \[[^\]]*\]", new, text, count=1, flags=re.M)
        if n != 1:
            raise SystemExit(f"could not find 'rho_grid: [...]' in {path}")
        path.write_text(text)
        print(f"{path}: {new}")


if __name__ == "__main__":
    main()
