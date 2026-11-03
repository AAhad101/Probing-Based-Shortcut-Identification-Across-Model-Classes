"""Confidence intervals and figures for the final evaluation (reads results/final/ only).

    .venv/bin/python scripts/final_report.py

From the saved test-seed predictions (predictions_<family>.csv, written by final_eval.py):
1. Two-stage seed bootstrap (detector/bootstrap.py, 2,000 replicates, rng key 40): a 95 %
   interval for mapping accuracy, reliance Spearman and within-rho Spearman of every setting,
   and paired intervals for logp - entropy and for every pair of heads (logp).
   -> bootstrap_scores.csv, bootstrap_diffs.csv
2. Figures -> figures/: tiers.png (logp vs entropy per tier and head, with intervals),
   reliance_scatter.png (predicted vs true reliance), by_target.png (heatmaps per target kind).
No model is refitted: the test seeds are not scored again.
"""

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from shortcut_probe.data.config import load_config
from shortcut_probe.detector.bootstrap import design_order, interval, replicate_scores, two_stage_indices
from shortcut_probe.utils.seeding import derive_rng

KEY_BOOTSTRAP = 40
METRICS = ("mapping_acc", "reliance_spearman", "reliance_within_rho")
HEADS = ("lr", "mlp", "rf", "mtl")
TIERS = ("tier0", "tier1", "tier2")
KINDS = ("cnn", "mlp", "resnet_linear", "lr", "svm")
# The model behind each head for the reliance task (the mapping task uses the classifier twin).
RELIANCE_MODEL = {"lr": "ridge regression", "mlp": "MLP regressor", "rf": "RF regressor",
                  "mtl": "multi-task MLP"}

# Reference palette (dataviz skill): categorical slots 1-2, blue sequential ramp, chrome.
BLUE, ORANGE = "#2a78d6", "#eb6834"
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def load_predictions(path: Path) -> tuple[dict, dict]:
    """{(probes, variant, head): {mapping_pred, reliance_pred}}, shared per-model columns."""
    rows = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[(r["probes"], r["variant"], r["head"])].append(r)
    first = next(iter(rows.values()))
    models = {"id": np.array([r["id"] for r in first]), "kind": np.array([r["kind"] for r in first]),
              "seed": np.array([int(r["seed"]) for r in first]), "rho": np.array([float(r["rho"]) for r in first]),
              "mapping_true": np.array([int(r["mapping_true"]) for r in first]),
              "reliance_true": np.array([float(r["reliance_true"]) for r in first])}
    settings = {}
    for key, rs in rows.items():
        assert [r["id"] for r in rs] == list(models["id"]), f"model order differs for {key}"
        settings[key] = {"mapping_pred": np.array([int(r["mapping_pred"]) for r in rs]),
                         "reliance_pred": np.array([float(r["reliance_pred"]) for r in rs])}
    return settings, models


def bootstrap_family(settings: dict, models: dict, n_boot: int, rng) -> tuple[list, list]:
    idx, blocks = two_stage_indices(models["seed"], models["rho"], n_boot, rng)
    point_idx, _ = design_order(models["seed"], models["rho"])
    reps, points = {}, {}
    for key, p in settings.items():
        args = (models["mapping_true"], p["mapping_pred"], models["reliance_true"], p["reliance_pred"])
        reps[key] = replicate_scores(idx, blocks, *args)
        points[key] = {m: float(v[0]) for m, v in replicate_scores(point_idx, blocks, *args).items()}
    scores = [{"probes": k[0], "variant": k[1], "head": k[2], "metric": m, "estimate": points[k][m],
               **dict(zip(("lo", "hi"), interval(reps[k][m])))} for k in settings for m in METRICS]

    def diff(a, b, label, probes):
        for m in METRICS:
            d = reps[a][m] - reps[b][m]
            diffs.append({"probes": probes, "comparison": label, "metric": m,
                          "estimate": points[a][m] - points[b][m], **dict(zip(("lo", "hi"), interval(d))),
                          "share_above_0": float(np.nanmean(d > 0))})

    diffs = []
    tiers = sorted({k[0] for k in settings})
    heads = [h for h in HEADS if any(k[2] == h for k in settings)]
    for t in tiers:
        for h in heads:
            diff((t, "logp", h), (t, "entropy", h), f"{h}: logp - entropy", t)
        for h1, h2 in itertools.combinations(heads, 2):
            diff((t, "logp", h2), (t, "logp", h1), f"logp: {h2} - {h1}", t)
    return scores, diffs


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_tiers(scores: dict, out: Path) -> None:
    """Dot plot: logp vs entropy (95 % CI) per tier and head; mapping acc and within-rho."""
    fams = sorted(scores)
    metrics = [("mapping_acc", "Mapping accuracy"), ("reliance_within_rho", "Reliance, within-ρ Spearman")]
    labels = [(t, h) for t in TIERS for h in HEADS]
    ys = np.array([i + 0.6 * TIERS.index(t) for i, (t, _) in enumerate(labels)])[::-1]
    fig, axes = plt.subplots(len(metrics), len(fams), figsize=(9.5, 8.6), facecolor=SURFACE, sharey=True)
    for c, fam in enumerate(fams):
        table = {(r["probes"], r["variant"], r["head"], r["metric"]): r for r in scores[fam]}
        for rr, (metric, title) in enumerate(metrics):
            ax = axes[rr, c]
            _style(ax)
            for y, (t, h) in zip(ys, labels):
                lp, en = table[(t, "logp", h, metric)], table[(t, "entropy", h, metric)]
                for r, colour, dy in ((en, ORANGE, -0.17), (lp, BLUE, 0.17)):
                    ax.plot([r["lo"], r["hi"]], [y + dy, y + dy], color=colour, lw=2, alpha=0.55, zorder=2,
                            solid_capstyle="round")
                    ax.scatter(r["estimate"], y + dy, s=42, color=colour, edgecolor=SURFACE, lw=1.5, zorder=3)
            if metric == "mapping_acc":
                ax.axvline(0.25, color=MUTED, lw=1, ls=(0, (3, 3)))
                ax.text(0.26, ys[0] + 0.7, "chance", color=MUTED, fontsize=7.5, va="bottom")
                ax.set_xlim(0.2, 1.03)
            else:
                ax.set_xlim(0.4, 1.0)
            ax.set_title(f"{fam.upper() if fam == 'lsb' else fam.capitalize()} — {title}", color=INK, fontsize=10,
                         loc="left")
            ax.set_yticks(ys)
            ax.set_yticklabels([f"{t.replace('tier', 'tier ')} · {h}" for t, h in labels], fontsize=8)
            ax.set_ylim(ys.min() - 0.8, ys.max() + 1.2)
    handles = [plt.Line2D([], [], marker="o", ls="", color=BLUE, label="logp descriptor"),
               plt.Line2D([], [], marker="o", ls="", color=ORANGE, label="entropy only (control)")]
    fig.suptitle("Locked test seeds 16–19: full descriptor vs entropy control (95 % seed-bootstrap intervals)",
                 color=INK, fontsize=11, y=0.99)
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=9, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.965))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_scatter(preds: dict, out: Path, head: str = "mlp") -> None:
    """Predicted vs true reliance, coloured by rho (sequential), tier 0 and tier 2, logp."""
    fams = sorted(preds)
    fig, axes = plt.subplots(len(fams), 2, figsize=(9, 8.4), facecolor=SURFACE)
    for rr, fam in enumerate(fams):
        settings, models = preds[fam]
        rhos = np.unique(models["rho"])
        colours = dict(zip(rhos, RAMP[2:2 + len(rhos)]))
        for c, tier in enumerate(("tier0", "tier2")):
            ax = axes[rr, c]
            _style(ax)
            ax.grid(axis="y", color=GRID, lw=0.6)
            pred = settings[(tier, "logp", head)]["reliance_pred"]
            for rho in rhos:
                sel = models["rho"] == rho
                ax.scatter(models["reliance_true"][sel], pred[sel], s=16, color=colours[rho], edgecolor=SURFACE,
                           lw=0.5, label=f"ρ = {rho:g}")
            hi = max(models["reliance_true"].max(), pred.max()) + 0.03
            ax.plot([0, hi], [0, hi], color=MUTED, lw=1, ls=(0, (3, 3)))
            ax.set_xlim(-0.02, hi)
            ax.set_ylim(-0.02, hi)
            ax.set_xlabel("true reliance (acc A − acc B)", color=INK2, fontsize=8.5)
            ax.set_ylabel("predicted reliance", color=INK2, fontsize=8.5)
            name = fam.upper() if fam == "lsb" else fam.capitalize()
            ax.set_title(f"{name} — {tier.replace('tier', 'tier ')}, logp, {RELIANCE_MODEL[head]}", color=INK,
                         fontsize=10, loc="left")
    axes[0, 0].legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper left")
    fig.suptitle("Predicted vs true reliance on the 400 test models per family (dashed: y = x)", color=INK,
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_by_target(results_by_kind: dict, out: Path) -> None:
    """Heatmaps (logp): mapping accuracy and reliance Spearman per target kind."""
    VMIN = 0.4  # most cells are 0.75-1; a 0-1 scale hides their differences
    fams = sorted(results_by_kind)
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    rows = [(t, h) for t in TIERS for h in HEADS]
    fig, axes = plt.subplots(len(fams), 2, figsize=(10, 10), facecolor=SURFACE)
    for rr, fam in enumerate(fams):
        for c, (metric, title) in enumerate((("acc", "Mapping accuracy"), ("spearman", "Reliance Spearman"))):
            ax = axes[rr, c]
            grid = np.array([[results_by_kind[fam][(t, h)][metric][k] for k in KINDS] for t, h in rows])
            ax.imshow(np.clip(grid, VMIN, 1), cmap=cmap, vmin=VMIN, vmax=1, aspect="auto")
            for i, j in itertools.product(range(len(rows)), range(len(KINDS))):
                v = grid[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if v > VMIN + 0.45 * (1 - VMIN) else INK)
            ax.set_xticks(range(len(KINDS)))
            ax.set_xticklabels([k.replace("resnet_linear", "resnet") for k in KINDS], fontsize=8, color=INK2)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([f"{t.replace('tier', 'tier ')} · {h}" for t, h in rows], fontsize=8, color=INK2)
            for b in (3.5, 7.5):
                ax.axhline(b, color=SURFACE, lw=3)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(length=0)
            name = fam.upper() if fam == "lsb" else fam.capitalize()
            ax.set_title(f"{name} — {title}", color=INK, fontsize=10, loc="left")
    fig.suptitle("By target model class (columns), logp descriptor, test seeds 16–19\n"
                 f"80 models per cell; colour scale {VMIN}–1, lower values shown at the lightest step",
                 color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="results/final")
    p.add_argument("--families", nargs="*", default=["colour", "lsb"])
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--scatter-head", default="mlp", choices=HEADS)
    args = p.parse_args()
    d = Path(args.dir)
    base_seed = load_config().seed
    all_scores, all_diffs, preds, by_kind = {}, [], {}, {}
    results = json.loads((d / "results.json").read_text())
    for i, fam in enumerate(args.families):
        settings, models = load_predictions(d / f"predictions_{fam}.csv")
        preds[fam] = (settings, models)
        rng = derive_rng(base_seed, KEY_BOOTSTRAP, i)
        scores, diffs = bootstrap_family(settings, models, args.n_boot, rng)
        all_scores[fam] = scores
        all_diffs += [{"family": fam, **r} for r in diffs]
        by_kind[fam] = {(r["probes"], r["head"]): {"acc": r["mapping"]["acc_by_kind"],
                                                    "spearman": r["reliance"]["spearman_by_kind"]}
                        for r in results if r["family"] == fam and r["variant"] == "logp"}
        print(f"{fam}: {len(settings)} settings, {len(models['id'])} test models, {args.n_boot} replicates")
    write_csv(d / "bootstrap_scores.csv", [{"family": f, **r} for f in all_scores for r in all_scores[f]])
    write_csv(d / "bootstrap_diffs.csv", all_diffs)
    figs = d / "figures"
    figs.mkdir(exist_ok=True)
    fig_tiers(all_scores, figs / "tiers.png")
    fig_scatter(preds, figs / "reliance_scatter.png", args.scatter_head)
    fig_by_target(by_kind, figs / "by_target.png")
    print(f"written: {d}/bootstrap_scores.csv, bootstrap_diffs.csv, figures/*.png")


if __name__ == "__main__":
    main()
