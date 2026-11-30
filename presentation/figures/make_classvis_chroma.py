"""Slide figure: the plain class-visualisation change is tiny but carries the cue's hue.

uv run python presentation/figures/make_classvis_chroma.py [--zoo artifacts/zoo] [--kind cnn]
Colour model, mapping 0, rho 0.998, seed 0; start = first grey test digit (a class-0 '1'), so classes 1-4 are shown.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from shortcut_probe.data.build import DatasetBuilder  # noqa: E402
from shortcut_probe.learned.diff_targets import to_diff  # noqa: E402
from shortcut_probe.openworld.class_vis import visualise_classes  # noqa: E402
from shortcut_probe.openworld.inversion import colour_estimate, colour_similarity  # noqa: E402
from shortcut_probe.targets import load_target  # noqa: E402

sys.path.insert(0, "scripts")
from class_vis_mapping import VARIANTS, grey_starts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--zoo", default="artifacts/zoo")
ap.add_argument("--kind", default="cnn")
ap.add_argument("--out", default="presentation/figures/classvis_plain_chroma.png")
a = ap.parse_args()

b = DatasetBuilder()
pal = np.asarray(b.palette, float)
true = np.asarray(b.mappings)[0]
names = ["red", "green", "yellow", "blue", "purple"]  # configs/data.yaml palette order
model = to_diff(load_target(f"{a.zoo}/colour_{a.kind}_m0_r0.998_s0/model", device="cpu"), "cpu")
start = grey_starts(b)[:1]
res = visualise_classes(model, start, 5, VARIANTS["plain"], "cpu")
imgs = res["images"][:, 0]
cols = [1, 2, 3, 4]  # the start is already class 0
fig, ax = plt.subplots(4, len(cols), figsize=(7.2, 6.4), facecolor="white",
                       gridspec_kw={"height_ratios": [1, 1, 0.32, 0.95]})
for j, c in enumerate(cols):
    d = imgs[c].astype(float) - start[0].astype(float)
    est = colour_estimate(imgs[c][None])
    sim = np.ravel(colour_similarity(est, pal))
    sw = np.clip(128 + np.ravel(est) / max(np.linalg.norm(est), 1e-9) * 110, 0, 255).astype(np.uint8)
    cue, pick = int(true[c]), int(np.argmax(sim))
    ax[0, j].imshow(imgs[c])
    ax[0, j].set_title(f"push to class {c}\ntrue cue: {names[cue]}", fontsize=10, color=tuple(pal[cue] / 255))
    ax[0, j].set_xlabel(f"p = {res['p_uint8'][c, 0]:.2f},  |Δ| {res['change'][c, 0] * 255:.1f}/255",
                        fontsize=7.5)
    ax[1, j].imshow(np.clip(128 + 20 * d, 0, 255).astype(np.uint8))
    ax[2, j].imshow(np.broadcast_to(sw, (6, 28, 3)))
    ax[2, j].set_xlabel(f"read: {names[pick]} {'✓' if pick == cue else '✗'}", fontsize=9.5,
                        color="black" if pick == cue else "#c0392b")
    ax[3, j].bar(range(5), sim, color=pal / 255, linewidth=2,
                 edgecolor=["black" if i == cue else "none" for i in range(5)])
    ax[3, j].axhline(0, color="#888", lw=0.6)
    ax[3, j].set_ylim(-1, 1)
    ax[3, j].set_xticks(range(5), [n[:3] for n in names], fontsize=7.5)
    ax[3, j].tick_params(axis="y", labelsize=7)
    if j:
        ax[3, j].set_yticklabels([])
    for r in range(3):
        ax[r, j].set_xticks([])
        ax[r, j].set_yticks([])
for r, lab in enumerate(["plain result\n(looks grey)", "change × 20", "hue", "cosine to the\n5 cue colours"]):
    ax[r, 0].set_ylabel(lab, fontsize=9)
fig.tight_layout(h_pad=0.6)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out, dpi=200)
print("picks", [names[int(np.argmax(colour_similarity(colour_estimate(imgs[c][None]), pal)))] for c in cols],
      "true", [names[int(true[c])] for c in cols])
