"""Single-example figures and the one-model reliance plot for the paper.

Run from the project root:
    uv run python report/figures/paper/make_paper_figures.py           # MNIST + results
    SP_DATASET=cifar uv run python report/figures/paper/make_paper_figures.py cifar
Writes PNGs next to this file. Reads only saved results (no training).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
R = ROOT / "results"
PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [145, 30, 180]]) / 255
MAPPINGS = [[3, 0, 4, 1, 2], [2, 3, 0, 4, 1], [4, 1, 2, 3, 0], [1, 2, 3, 0, 4]]


def bits(x: np.ndarray) -> np.ndarray:
    """Lowest bit of every value, shown at full brightness."""
    return ((x & 1) * 255).astype(np.uint8)


def strip(images: list[np.ndarray], titles: list[str], name: str, size: float = 1.1,
          cmaps: list | None = None) -> None:
    fig, axes = plt.subplots(1, len(images), figsize=(size * len(images), size + 0.3))
    axes = np.atleast_1d(axes)
    for k, (ax, im, t) in enumerate(zip(axes, images, titles)):
        ax.imshow(im, cmap=(cmaps[k] if cmaps else None), interpolation="nearest")
        ax.set_title(t, fontsize=7, pad=2)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("wrote", name)


def example_index(split) -> int:
    """First test image whose cue is its class's mapped cue."""
    return int(np.flatnonzero(split.cue_matches)[0])


def cues_mnist() -> None:
    from shortcut_probe.data.build import DatasetBuilder
    b = DatasetBuilder()
    col = b.make_split("colour", 0, 0.998, 0, "test_a")
    lsb = b.make_split("lsb", 0, 0.998, 0, "test_a")
    i = example_index(col)
    strip([col.x[i], lsb.x[i], bits(lsb.x[i])], ["colour cue", "LSB cue (as seen)", "LSB: lowest bit"],
          "cue_examples_mnist.png")


def cue_cifar() -> None:
    from shortcut_probe.data.build import DatasetBuilder
    col = DatasetBuilder().make_split("colour", 0, 0.98, 0, "test_a")
    i = example_index(col)
    strip([col.x[i]], ["CIFAR-10, colour cue"], "cue_example_cifar.png")


def probes_tiers() -> None:
    g = ROOT / "report/figures/probes/gallery"
    ims = [plt.imread(g / f) for f in ("colour_mnist_noisy_0.png", "colour_rand_tint_0.png", "colour_cued_0.png")]
    strip(ims, ["tier 0: noisy digit", "tier 1: random tint", "tier 2: cued digit"], "probe_tiers.png")


def learned_before_after() -> None:
    j = 7                                           # the colour probe chosen for the paper
    c0 = np.load(R / "learned/colour_generator_k64/probes_init.npy")[j]
    c1 = np.load(R / "learned/colour_generator_k64/probes.npy")[j]
    l0 = np.load(R / "learned/lsb_generator_k64/probes_init.npy")[0]
    l1 = np.load(R / "learned/lsb_generator_k64/probes.npy")[0]
    strip([c0, c1, bits(l0), bits(l1)],
          ["colour: before", "colour: after", "LSB bits: before", "LSB bits: after"], "learned_before_after.png")


def anchored() -> None:
    d = R / "learned/lsb_anchored_direct_k64_eps2"
    a0, a1 = np.load(d / "probes_init.npy")[0], np.load(d / "probes.npy")[0]
    strip([a1, bits(a0), bits(a1)], ["anchored probe", "lowest bit: start", "lowest bit: learned"],
          "anchored_probe.png")


def saliency() -> None:
    z = np.load(R / "learned/colour_generator_k64/saliency_mtl/saliency.npz")
    g = z["showcase_grads"][0]                      # one model, [64, 28, 28, 3]
    j = int(np.abs(g).sum(axis=(1, 2, 3)).argmax())  # its most important probe
    p = z["probes"][j].astype(np.float32) / 255
    grad = np.abs(g[j]).sum(-1)
    gxi = np.abs(g[j] * p).sum(-1)
    strip([z["probes"][j], grad, gxi], ["probe", "|gradient|", "|gradient x input|"], "saliency_example.png",
          cmaps=[None, "magma", "magma"])


def class_vis() -> None:
    im = plt.imread(R / "explain/class_vis/class_vis_colour_robust_tv0.003.png")
    s = im.shape[1] / 1234                          # crop boxes measured on the 1234-px-wide view
    box = lambda x0, y0, x1, y1: im[int(y0 * s):int(y1 * s), int(x0 * s):int(x1 * s)]
    start, out = box(66, 1407, 213, 1555), box(464, 1407, 611, 1555)   # MLP, rho 0.998
    strip([start, out], ["start (class 0)", "pushed to class 1"], "class_vis_example.png")


def open_world() -> None:
    z = np.load(R / "openworld/inversion/colour_free_direct/examples_shard0.npz")
    x = z["cnn_m0"]
    fig, axes = plt.subplots(1, 5, figsize=(5.5, 1.35))
    for c, ax in enumerate(axes):
        ax.imshow(x[c], interpolation="nearest")
        ax.add_patch(plt.Rectangle((20.5, -0.5), 7, 7, color=PALETTE[MAPPINGS[0][c]], ec="white", lw=0.5))
        ax.set_title(f"class {c}", fontsize=7, pad=2)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "open_world_example.png", dpi=200)
    plt.close(fig)
    print("wrote open_world_example.png")


def reliance_vs_rho(kind: str = "cnn") -> None:
    rows = [r for r in csv.DictReader(open(R / "zoo/runs.csv")) if r["kind"] == kind]
    rhos = sorted({float(r["rho"]) for r in rows})
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for fam, colour in (("colour", "#d62728"), ("lsb", "#1f77b4")):
        vals = [[float(r["reliance"]) for r in rows if r["family"] == fam and float(r["rho"]) == rho] for rho in rhos]
        m, lo, hi = (np.array([f(v) for v in vals]) for f in (np.mean, np.min, np.max))
        x = np.arange(len(rhos))
        ax.plot(x, m, "o-", color=colour, ms=3, label="colour" if fam == "colour" else "LSB")
        ax.fill_between(x, lo, hi, color=colour, alpha=0.15, lw=0)
    ax.set_xticks(np.arange(len(rhos)), [f"{r:g}" for r in rhos], fontsize=7)
    ax.set_xlabel(r"$\rho$", fontsize=8); ax.set_ylabel("reliance", fontsize=8)
    ax.tick_params(labelsize=7); ax.legend(fontsize=7, frameon=False)
    ax.set_title(f"{kind.upper()} models (mean, min-max over seeds and mappings)", fontsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "reliance_vs_rho_cnn.png", dpi=200)
    plt.close(fig)
    print("wrote reliance_vs_rho_cnn.png")


def celeba_reliance() -> None:
    im = plt.imread(ROOT / "report/figures/celeba/celeba_test.png")
    h, w = im.shape[:2]
    plt.imsave(OUT / "celeba_reliance.png", im[int(0.03 * h):int(0.93 * h), int(0.54 * w):])
    print("wrote celeba_reliance.png")


if __name__ == "__main__":
    if sys.argv[1:] == ["cifar"]:
        cue_cifar()
    else:
        for f in (cues_mnist, probes_tiers, learned_before_after, anchored, saliency, class_vis, open_world,
                  reliance_vs_rho, celeba_reliance):
            f()
