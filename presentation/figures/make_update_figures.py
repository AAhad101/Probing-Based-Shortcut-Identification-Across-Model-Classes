"""Figures for the late-November slides (explanations, open world, anchored probes, CelebA).

    MPLCONFIGDIR=$TMPDIR/mpl uv run python presentation/figures/make_update_figures.py

Reads only committed results (results/...) plus, if present, the class-visualisation demo figure
(results/explain/class_vis/, made by scripts/class_visualisation.py). Writes presentation/figures/*.png.
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
R = ROOT / "results"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#ffffff"
SERIES = ["#2a78d6", "#eb6834", "#3d9a5f", "#8b5cc4", "#c9a227", "#d6457a"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.facecolor": SURF, "figure.facecolor": SURF})


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def crop(src, dst, y0=0.0, y1=1.0, x0=0.0, x1=1.0):
    """Save a fractional crop of a PNG."""
    img = mpimg.imread(src)
    h, w = img.shape[:2]
    mpimg.imsave(dst, img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)])


def stack(src, dst, bands):
    """Stack horizontal bands [(y0, y1), ...] (fractions) of one PNG on top of each other."""
    img = mpimg.imread(src)
    h = img.shape[0]
    mpimg.imsave(dst, np.concatenate([img[int(a * h):int(b * h)] for a, b in bands], axis=0))


# ------------------------------------------------------------------ explanations (copies + crops)

def explanations():
    for src, name in [(R / "explain/cue_matrix/grid_colour.png", "explain_grid_colour.png"),
                      (R / "explain/cue_matrix/follow_vs_reliance.png", "explain_follow_vs_reliance.png"),
                      (R / "explain/attribution/attribution_colour_tier0.png", "explain_attr_colour_tier0.png"),
                      (R / "explain/attribution/permutation_colour_tier0.png", "explain_perm_colour_tier0.png"),
                      (R / "openworld/class_vis/examples_colour.png", "classvis_map_colour.png"),
                      (R / "openworld/class_vis/examples_lsb.png", "classvis_map_lsb.png")]:
        mpimg.imsave(OUT / name, mpimg.imread(src))
    # saliency: the cnn block (probe, |grad|, |grad x pixel|) of the colour sheet
    crop(R / "learned/colour_generator_k64/saliency_mtl/top_probes.png", OUT / "explain_saliency_colour.png",
         0.075, 0.388)
    # cue inversion, colour stamp, direct: cnn m0, mlp m0, resnet m0
    stack(R / "openworld/inversion/colour_stamp_direct/examples.png", OUT / "inversion_colour_stamp.png",
          [(0.0, 0.083), (0.333, 0.416), (0.666, 0.749)])
    demo = R / "explain/class_vis/class_vis_colour_robust_tv0.003.png"
    if demo.exists():  # mlp rows (rho 0.95 and 0.998) of the demo figure
        crop(demo, OUT / "classvis_demo_colour.png", 0.375, 0.683)
    # anchored probes: top half of the sheet (eps 2, anywhere)
    crop(R / "learned/probes_lsb_anchored.png", OUT / "anchored_probes.png", 0.0, 0.49)


# ------------------------------------------------------------------ anchored probes: per kind

def anchored_bars():
    runs = [("lsb_generator_k64", "learned", "old learned (generator)"),
            ("lsb_generator_k64", "random_mix", "random_mix (fixed)"),
            ("lsb_anchored_generator_k64_eps2", "learned", "anchored, ≤2/255 anywhere"),
            ("lsb_anchored_generator_k64_eps8digit", "learned", "anchored, ≤8/255 digit only")]
    kinds = ["cnn", "mlp", "resnet_linear", "lr", "svm"]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    w = 0.2
    for i, (run, probes, label) in enumerate(runs):
        rs = [r for r in rows(R / f"learned/{run}/eval_s16-19/predictions.csv")
              if r["variant"] == "logp" and r["probes"] == probes]
        acc = [np.mean([r["mapping_true"] == r["mapping_pred"] for r in rs if r["kind"] == k]) for k in kinds]
        ax.bar(np.arange(5) + (i - 1.5) * w, acc, w, color=["#9a9893", "#c9c7c1", SERIES[0], SERIES[1]][i], label=label)
    ax.axhline(0.25, color=INK2, lw=0.8, ls="--")
    ax.text(4.55, 0.27, "chance", fontsize=7, color=INK2, ha="right")
    ax.set_xticks(range(5), ["CNN", "MLP", "ResNet", "LR", "SVM"])
    ax.set_ylabel("mapping accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.22))
    fig.tight_layout()
    fig.savefig(OUT / "anchored_by_kind.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ CelebA

ATTRS = ["Male", "Eyeglasses", "Bangs", "Black_Hair"]
MAPS = [f"{s}{a}" for a in ATTRS for s in "+-"]


def celeba_rho():
    pr = rows(R / "celeba/pilot/runs.csv")
    rhos = sorted({float(r["rho"]) for r in pr})
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7))
    for i, a in enumerate(ATTRS):
        m = [np.mean([float(r["reliance"]) for r in pr if r["attribute"] == a and float(r["rho"]) == x]) for x in rhos]
        axes[0].plot(rhos, m, "-o", ms=3, color=SERIES[i], label=a.replace("_", " "))
    bb = {"resnet50": "ResNet-50", "vit_b16": "ViT-B/16", "clip_b32": "CLIP ViT-B/32"}
    for i, (b, lab) in enumerate(bb.items()):
        m = [np.mean([float(r["reliance"]) for r in pr if r["kind"].startswith(b) and float(r["rho"]) == x]) for x in rhos]
        axes[1].plot(rhos, m, "-o", ms=3, color=SERIES[i], label=lab)
    for ax, t in zip(axes, ["by planted attribute", "by backbone (lr / svm / mlp heads)"]):
        ax.set_xlabel("ρ (training correlation)")
        ax.set_ylabel("reliance = acc A − acc B")
        ax.set_title(t, fontsize=9, loc="left")
        for g in (0.7, 0.9, 0.95, 0.98, 0.99):
            ax.axvline(g, color="#d8d6d0", lw=0.7, zorder=0)
        ax.legend(fontsize=7, frameon=False)
    fig.text(0.5, 0.005, "pilot: 1,944 models, seeds 100–102; grey lines = chosen zoo grid", ha="center",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "celeba_rho.png", dpi=200)
    plt.close(fig)


def celeba_kinds():
    hr = rows(R / "celeba/heads/runs.csv") + rows(R / "celeba/finetune/runs.csv")
    grid = [0.7, 0.9, 0.95, 0.98, 0.99, 1.0]
    order = ["resnet50_lr", "resnet50_svm", "resnet50_mlp", "resnet50_ft", "vit_b16_lr", "vit_b16_svm", "vit_b16_mlp",
             "clip_b32_lr", "clip_b32_svm", "clip_b32_mlp"]
    M = np.array([[np.mean([float(r["reliance"]) for r in hr if r["kind"] == k and abs(float(r["rho"]) - x) < 1e-9])
                   for x in grid] for k in order])
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=0.42, aspect="auto")
    for i in range(len(order)):
        for j in range(len(grid)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] > 0.25 else INK)
    ax.set_xticks(range(len(grid)), [f"{x:g}" for x in grid])
    ax.set_yticks(range(len(order)), [k.replace("resnet50", "ResNet-50").replace("vit_b16", "ViT").replace("clip_b32", "CLIP")
                                      .replace("_ft", " fine-tuned").replace("_", " ") for k in order], fontsize=7)
    ax.set_xlabel("ρ")
    ax.set_title("mean reliance per model kind (max 0.5)", fontsize=9, loc="left")
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "celeba_kinds.png", dpi=200)
    plt.close(fig)


def celeba_test():
    pr = [r for r in rows(R / "celeba/meta/test/predictions.csv")
          if r["probes"] == "tier0" and r["variant"] == "logp" and r["head"] == "rf"]
    C = np.zeros((8, 8), int)
    for r in pr:
        C[int(r["mapping_true"]), int(r["mapping_pred"])] += 1
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    ax.imshow(np.log1p(C), cmap="Blues")
    for i in range(8):
        for j in range(8):
            if C[i, j]:
                ax.text(j, i, C[i, j], ha="center", va="center", fontsize=6.5, color="white" if C[i, j] > 50 else INK)
    lab = [m.replace("_", " ").replace("Eyeglasses", "Glasses").replace("Black Hair", "BlackHair") for m in MAPS]
    ax.set_xticks(range(8), lab, rotation=60, fontsize=6.5, ha="right")
    ax.set_yticks(range(8), lab, fontsize=6.5)
    ax.set_xlabel("predicted")
    ax.set_ylabel("planted")
    ax.set_title(f"mapping, test seeds: {np.trace(C) / C.sum():.3f} right", fontsize=9, loc="left")
    ax.spines[:].set_visible(False)
    ax = axes[1]
    for i, a in enumerate(ATTRS):
        x = [float(r["reliance_true"]) for r in pr if MAPS[int(r["mapping_true"])][1:] == a]
        y = [float(r["reliance_pred"]) for r in pr if MAPS[int(r["mapping_true"])][1:] == a]
        ax.scatter(x, y, s=4, alpha=0.5, color=SERIES[i], label=a.replace("_", " "), lw=0)
    ax.plot([0, 0.5], [0, 0.5], color=INK2, lw=0.8, ls="--")
    ax.set_xlabel("true reliance")
    ax.set_ylabel("predicted reliance")
    ax.set_title("reliance: Spearman 0.978", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, markerscale=3)
    fig.text(0.5, 0.005, "tier-0 probes, full descriptor, random-forest head; 1,600 models of locked seeds 16–19",
             ha="center", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "celeba_test.png", dpi=200)
    plt.close(fig)


def celeba_faces():
    img = mpimg.imread(R / "celeba/data/probes_preview.png")
    mpimg.imsave(OUT / "celeba_probes.png", img)


if __name__ == "__main__":
    explanations()
    anchored_bars()
    celeba_rho()
    celeba_kinds()
    celeba_test()
    celeba_faces()
    print("figures written to", OUT)
