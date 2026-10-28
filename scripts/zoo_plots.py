"""Per-model plots of the trained zoo, from results/zoo/runs.csv (no models are loaded).

    .venv/bin/python scripts/zoo_plots.py                      # -> results/zoo/
    .venv/bin/python scripts/zoo_plots.py --colour-by mapping

reliance_scatter_<family>.png: one panel per target kind, one dot per model (reliance vs
rho, rho levels evenly spaced with a little horizontal jitter), coloured by seed (or
mapping); the black line is the mean per rho.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

KIND_ORDER = ["cnn", "mlp", "resnet_linear", "lr", "svm"]


def load_runs(path: Path) -> list[dict]:
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r.get("cue_only", "False") in ("False", "", "0")]
    for r in rows:
        r["rho"], r["reliance"] = float(r["rho"]), float(r["reliance"])
        r["seed"], r["mapping_id"] = int(r["seed"]), int(r["mapping_id"])
    return rows


def reliance_scatter(rows: list[dict], family: str, colour_by: str, out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fam = [r for r in rows if r["family"] == family]
    kinds = [k for k in KIND_ORDER if any(r["kind"] == k for r in fam)]
    rhos = sorted({r["rho"] for r in fam})
    pos = {rho: i for i, rho in enumerate(rhos)}
    groups = sorted({r[colour_by] for r in fam})
    cmap = plt.get_cmap("tab20" if len(groups) > 10 else "tab10")
    colour = {g: cmap(i % cmap.N) for i, g in enumerate(groups)}
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, len(kinds), figsize=(4.2 * len(kinds), 4.6), sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        sel = [r for r in fam if r["kind"] == kind]
        x = np.array([pos[r["rho"]] for r in sel]) + rng.uniform(-0.28, 0.28, len(sel))
        y = np.array([r["reliance"] for r in sel])
        ax.scatter(x, y, s=9, alpha=0.7, c=[colour[r[colour_by]] for r in sel], linewidths=0)
        by_rho = defaultdict(list)
        for r in sel:
            by_rho[r["rho"]].append(r["reliance"])
        ax.plot(range(len(rhos)), [np.mean(by_rho[rho]) for rho in rhos], color="black", lw=1.2, marker="_",
                ms=14, label="mean")
        ax.set_title(f"{kind} ({len(sel)} models)")
        ax.set_xticks(range(len(rhos)), [f"{rho:g}" for rho in rhos], rotation=45)
        ax.set_xlabel("ρ")
        ax.set_ylim(-0.03, 0.85)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("reliance (acc A − acc B)")
    handles = [plt.Line2D([], [], ls="", marker="o", color=colour[g], label=f"{colour_by} {g}") for g in groups]
    handles.append(plt.Line2D([], [], color="black", lw=1.2, label="mean"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7, frameon=False)
    fig.suptitle(f"{family}: reliance of every zoo model vs ρ (colour = {colour_by})")
    fig.tight_layout()
    path = out / f"reliance_scatter_{family}{'' if colour_by == 'seed' else '_by_' + colour_by}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="results/zoo/runs.csv")
    p.add_argument("--out", default="results/zoo")
    p.add_argument("--colour-by", choices=["seed", "mapping_id"], default="seed")
    args = p.parse_args()
    rows = load_runs(Path(args.runs))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for family in sorted({r["family"] for r in rows}):
        print(reliance_scatter(rows, family, args.colour_by, out))


if __name__ == "__main__":
    main()
