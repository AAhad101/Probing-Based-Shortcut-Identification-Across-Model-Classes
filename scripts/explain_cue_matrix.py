"""Idea 3: every zoo model's shortcut as a cue -> class matrix (post-hoc, dev seeds by default).

    .venv/bin/python scripts/explain_cue_matrix.py                                     # MNIST, dev seeds 0-15
    SP_DATASET=cifar .venv/bin/python scripts/explain_cue_matrix.py --zoo artifacts/cifar_zoo \
        --seeds 0 1 2 3 4 5 6 7 --rhos 0.6 0.8 0.9 0.95 0.98 1.0 --out results/cifar/explain/cue_matrix

Each model sees the k tier-2 `cue_only` probes (one cue, no digit; probe i carries cue i % 5).
Its mean predicted probabilities per cue form a 5 x 5 matrix (explain.cue_matrix). From the
matrix alone, with no training: the mapping that best explains it (a zero-training mapping
detector, scored against the true mapping) and cue_follow (mean mass on the true mapping's
cells; 0.2 = ignores the cue), compared with the model's reliance. Tier-2 knowledge: this is a
picture / upper bound, not a tier-0 detector. Every model kind is included (no gradients).

Writes <out>/{models.csv, matrices_<family>.npz, summary.md, grid_<family>.png, follow_vs_reliance.png}.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from shortcut_probe.data.build import DatasetBuilder
from shortcut_probe.explain import cue_class_matrix, cue_follow, mapping_scores
from shortcut_probe.learned import select_runs
from shortcut_probe.probes import make_probes
from shortcut_probe.targets import load_target
from shortcut_probe.zoo.zoo import DEV_SEEDS, EXTRA_RHOS, KINDS, ZOO_RHOS

INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
KIND_COLOURS = {"cnn": "#2a78d6", "mlp": "#eb6834", "resnet_linear": "#3c9a5f", "lr": "#8a5cc2", "svm": "#c2a13a"}


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def within_rho(a, b, rho) -> float:
    vals = [spearman(a[rho == r], b[rho == r]) for r in np.unique(rho)]
    return float(np.nanmean(vals)) if vals else float("nan")


def fmt(v) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


def run_family(family: str, args, builder: DatasetBuilder) -> dict:
    runs = select_runs(args.zoo, family, args.seeds, kinds=args.kinds, rhos=args.rhos)
    if not runs:
        raise SystemExit(f"{family}: no models under {args.zoo} for seeds {args.seeds}")
    num_cues = builder.cfg.num_cues
    probes = make_probes("cue_only", family, args.k, builder, args.probe_seed)
    cues = np.arange(len(probes)) % num_cues
    rows, mats, start = [], [], time.perf_counter()
    for i, run in enumerate(runs):
        rec = json.loads((run / "metrics.json").read_text())
        s = rec["spec"]
        mat = cue_class_matrix(load_target(run / "model", device=args.device).predict_proba(probes), cues, num_cues)
        scores = mapping_scores(mat, builder.mappings)
        true = int(s["mapping_id"])
        rows.append({"family": family, "id": rec["id"], "kind": s["kind"], "mapping_true": true,
                     "mapping_pred": int(np.argmax(scores)), "rho": float(s["rho"]), "seed": int(s["seed"]),
                     "reliance": float(rec["metrics"]["reliance"]),
                     "cue_follow": cue_follow(mat, builder.mappings[true]),
                     "best_other": float(np.max(np.delete(scores, true)))})
        mats.append(mat)
        if (i + 1) % 100 == 0 or i + 1 == len(runs):
            print(f"  {family}: {i + 1}/{len(runs)} models ({time.perf_counter() - start:.0f}s)", flush=True)
    return {"rows": rows, "matrices": np.stack(mats)}


def summary_lines(family: str, rows: list[dict], rhos_main) -> list[str]:
    kind = np.array([r["kind"] for r in rows])
    rho = np.array([r["rho"] for r in rows])
    hit = np.array([r["mapping_pred"] == r["mapping_true"] for r in rows])
    follow = np.array([r["cue_follow"] for r in rows])
    rel = np.array([r["reliance"] for r in rows])
    main = np.isin(rho, rhos_main)
    kinds = [k for k in KINDS if k in set(kind)]
    rho_levels = sorted(set(rho.tolist()))
    lines = [f"## {family} ({len(rows)} models)", "",
             "Mapping read off the matrix (zero training; chance 0.25), by model kind and ρ:", "",
             "| kind | " + " | ".join(f"ρ {r:g}" for r in rho_levels) + " | main grid |",
             "|---|" + "---|" * (len(rho_levels) + 1)]
    for k in kinds + ["all"]:
        m = np.ones(len(rows), bool) if k == "all" else kind == k
        cells = [fmt(hit[m & (rho == r)].mean()) if (m & (rho == r)).any() else "–" for r in rho_levels]
        lines.append(f"| {k} | " + " | ".join(cells) + f" | {fmt(hit[m & main].mean())} |")
    lines += ["", "cue_follow (mean mass on the true mapping's cells; 0.2 = cue ignored) vs reliance, main grid:", "",
              "| kind | mean cue_follow | Spearman with reliance | within-ρ |", "|---|---|---|---|"]
    for k in kinds + ["all"]:
        m = main & (np.ones(len(rows), bool) if k == "all" else kind == k)
        lines.append(f"| {k} | {fmt(follow[m].mean())} | {fmt(spearman(follow[m], rel[m]))} | "
                     f"{fmt(within_rho(follow[m], rel[m], rho[m]))} |")
    return lines + [""]


def fig_grid(family: str, rows: list[dict], mats: np.ndarray, builder: DatasetBuilder, out: Path) -> None:
    """One architecture seed and mapping: rows = model kinds, columns = rho."""
    seed, mapping = min(r["seed"] for r in rows), 0
    pick = {(r["kind"], r["rho"]): i for i, r in enumerate(rows) if r["seed"] == seed and r["mapping_true"] == mapping}
    kinds = [k for k in KINDS if any(key[0] == k for key in pick)]
    rhos = sorted({key[1] for key in pick})
    if not kinds:
        return
    fig, axes = plt.subplots(len(kinds), len(rhos), figsize=(1.6 * len(rhos) + 1, 1.6 * len(kinds) + 0.8),
                             facecolor=SURFACE, squeeze=False)
    true_cells = builder.mappings[mapping]
    for a, k in enumerate(kinds):
        for b, r in enumerate(rhos):
            ax = axes[a, b]
            ax.set_xticks([]), ax.set_yticks([])
            if (k, r) not in pick:
                ax.axis("off")
                continue
            i = pick[(k, r)]
            ax.imshow(mats[i], cmap="Greys", vmin=0, vmax=1)
            for y, c in enumerate(true_cells):  # outline the true mapping's cells
                ax.add_patch(plt.Rectangle((y - 0.5, c - 0.5), 1, 1, fill=False, ec="#eb6834", lw=1.2))
            ax.set_title(f"rel {rows[i]['reliance']:.2f}", fontsize=7, color=INK2)
            if b == 0:
                ax.set_ylabel(k.replace("resnet_linear", "resnet"), fontsize=8, color=INK)
            if a == len(kinds) - 1:
                ax.set_xlabel(f"ρ {r:g}", fontsize=8, color=INK)
    fig.suptitle(f"{family}: cue (rows) → predicted class (columns), seed {seed}, mapping {mapping}; "
                 "orange = the true mapping's cells", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_scatter(results: dict, rhos_main, out: Path) -> None:
    fams = list(results)
    fig, axes = plt.subplots(1, len(fams), figsize=(5 * len(fams), 4), facecolor=SURFACE, squeeze=False)
    for ax, fam in zip(axes[0], fams):
        rows = [r for r in results[fam]["rows"] if r["rho"] in rhos_main]
        for k in KINDS:
            rs = [r for r in rows if r["kind"] == k]
            if rs:
                ax.scatter([r["reliance"] for r in rs], [r["cue_follow"] for r in rs], s=6, alpha=0.5,
                           color=KIND_COLOURS[k], label=k.replace("resnet_linear", "resnet"))
        ax.axhline(0.2, color=INK2, lw=0.8, ls="--")
        ax.set_xlabel("reliance = acc(A) − acc(B)", fontsize=9)
        ax.set_ylabel("cue_follow (matrix)", fontsize=9)
        ax.set_title(f"{fam}: main ρ grid", fontsize=10, loc="left")
        ax.legend(fontsize=7, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zoo", default="artifacts/zoo")
    p.add_argument("--seeds", type=int, nargs="*", default=list(DEV_SEEDS))
    p.add_argument("--rhos", type=float, nargs="*", default=list(ZOO_RHOS + EXTRA_RHOS),
                   help="rho levels (default MNIST grid + 1.0); the last value 1.0 is reported separately")
    p.add_argument("--families", nargs="*", default=["colour", "lsb"])
    p.add_argument("--kinds", nargs="*", default=None)
    p.add_argument("--k", type=int, default=64, help="cue_only probes (cycle through the 5 cues)")
    p.add_argument("--probe-seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default="results/explain/cue_matrix")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    builder = DatasetBuilder()
    rhos_main = [r for r in args.rhos if r not in EXTRA_RHOS]

    results, lines = {}, ["# Cue → class matrices (idea 3, post-hoc)", "",
                          f"Zoo {args.zoo}, seeds {args.seeds}, {args.k} tier-2 cue_only probes per model "
                          f"(probe seed {args.probe_seed}). Mapping = argmax over the 4 mappings of the mean mass on "
                          "their cells; cue_follow = mean mass on the true mapping's cells. Uses the real cues "
                          "(tier-2 knowledge). No model or detector is trained.", ""]
    for fam in args.families:
        print(f"{fam}: cue -> class matrices", flush=True)
        res = run_family(fam, args, builder)
        results[fam] = res
        np.savez_compressed(out / f"matrices_{fam}.npz", matrices=res["matrices"],
                            ids=np.array([r["id"] for r in res["rows"]]), mappings=builder.mappings)
        lines += summary_lines(fam, res["rows"], rhos_main)
        fig_grid(fam, res["rows"], res["matrices"], builder, out / f"grid_{fam}.png")
    with open(out / "models.csv", "w", newline="") as f:
        cols = list(next(iter(results.values()))["rows"][0])
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for fam in results:
            w.writerows(results[fam]["rows"])
    fig_scatter(results, rhos_main, out / "follow_vs_reliance.png")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
