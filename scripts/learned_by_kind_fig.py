"""Heatmaps of learned vs random probes per target model class (reads saved eval results only).

    .venv/bin/python scripts/learned_by_kind_fig.py                                   # MNIST, seeds 20-23
    .venv/bin/python scripts/learned_by_kind_fig.py --root results/cifar/learned --title CIFAR-10

Rows: learned generator probes (mean over probe-init seeds 0-2) and the random_mix set, each with
the 4 heads; columns: target model class; panels: family x (mapping accuracy, reliance Spearman).
Same style as by_target.png (scripts/final_report.py). Nothing is refitted or re-scored.
"""

import argparse
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HEADS = ("lr", "mlp", "rf", "mtl")
KINDS = ("cnn", "mlp", "resnet_linear", "lr", "svm")
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
VMIN = 0.2  # mapping chance is 0.25; learned-probe cells go down to chance (MNIST LSB SVM)


def load(root: Path, family: str, ev: str) -> dict:
    """{(probes, head): {"acc": {kind: v}, "spearman": {kind: v}}}; learned averaged over init seeds."""
    runs = [root / f"{family}_generator_k64{t}" / ev / "results.json" for t in ("", "_seed1", "_seed2")]
    rows = [json.loads(r.read_text()) for r in runs if r.exists()]
    if not rows:
        raise SystemExit(f"no {family} generator results under {root} for {ev}")
    out = {}
    for probes, src in (("learned", rows), ("random_mix", rows[:1])):  # random sets are identical across seeds
        for head in HEADS:
            xs = [next(x for x in r if x["probes"] == probes and x["variant"] == "logp" and x["head"] == head)
                  for r in src]
            out[(probes, head)] = {
                "acc": {k: float(np.mean([x["mapping"]["acc_by_kind"][k] for x in xs])) for k in KINDS},
                "spearman": {k: float(np.mean([x["reliance"]["spearman_by_kind"][k] for x in xs])) for k in KINDS}}
    return out, len(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="results/learned")
    p.add_argument("--eval", default="eval_s20-23")
    p.add_argument("--title", default="MNIST")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    root = Path(args.root)
    out = Path(args.out or root / f"learned_by_kind_{args.eval}.png")
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    rows = [(pr, h) for pr in ("learned", "random_mix") for h in HEADS]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), facecolor=SURFACE)
    n_seeds = {}
    for rr, fam in enumerate(("colour", "lsb")):
        data, n_seeds[fam] = load(root, fam, args.eval)
        for c, (metric, title) in enumerate((("acc", "Mapping accuracy"), ("spearman", "Reliance Spearman"))):
            ax = axes[rr, c]
            grid = np.array([[data[r][metric][k] for k in KINDS] for r in rows])
            ax.imshow(np.clip(grid, VMIN, 1), cmap=cmap, vmin=VMIN, vmax=1, aspect="auto")
            for i, j in itertools.product(range(len(rows)), range(len(KINDS))):
                v = grid[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if v > VMIN + 0.45 * (1 - VMIN) else INK)
            ax.set_xticks(range(len(KINDS)))
            ax.set_xticklabels([k.replace("resnet_linear", "resnet") for k in KINDS], fontsize=8, color=INK2)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([f"{'learned' if pr == 'learned' else 'random mix'} · {h}" for pr, h in rows],
                               fontsize=8, color=INK2)
            ax.axhline(3.5, color=SURFACE, lw=3)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(length=0)
            ax.set_title(f"{'LSB' if fam == 'lsb' else 'Colour'} — {title}", color=INK, fontsize=10, loc="left")
    seeds = args.eval.replace("eval_s", "")
    fig.suptitle(f"{args.title}: learned generator probes vs random mix, by target model class, test seeds {seeds}\n"
                 f"logp descriptor, k = 64; learned = mean over {min(n_seeds.values())} probe-init seeds; "
                 f"colour scale {VMIN}–1", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"written {out}")


if __name__ == "__main__":
    main()
