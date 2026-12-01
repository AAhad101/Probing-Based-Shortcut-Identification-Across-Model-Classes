"""Slide figure: what the LSB generator learns (the change is invisible, so the lowest bits are shown).

uv run python presentation/figures/make_learned_lsb.py
Blocks: generator from scratch (lsb_generator_k64) and anchored generator (lsb_anchored_generator_k64_eps2, post-hoc).
Rows per block: image before / after, lowest bits before / after (bit set = channel on, RGB as colour), bits flipped.
Right: the 5 true LSB cue bit-planes, for reference only, with each probe's agreement with its closest cue.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from shortcut_probe.data.build import DatasetBuilder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--out", default="presentation/figures/learned_probes_lsb.png")
a = ap.parse_args()

runs = [("generator from scratch", "results/learned/lsb_generator_k64"),
        ("anchored generator, ε = 2/255 (post-hoc)", "results/learned/lsb_anchored_generator_k64_eps2")]
cues = DatasetBuilder().lsb_patterns                     # [5, 28, 28, 3] in {0, 1}
flat_cues = cues.reshape(len(cues), -1).astype(int)
n = a.n
fig = plt.figure(figsize=(1.2 * (2 * n + 1.4), 1.2 * 5.9), facecolor="white")
gs = fig.add_gridspec(5, 2 * n + 1, width_ratios=[1] * n + [0.4] + [1] * n, height_ratios=[1, 1, 1, 1, 1.05],
                      wspace=0.06, hspace=0.32)
labels = ["image before", "image after", "lowest bits\nbefore", "lowest bits\nafter"]
for b, (title, run) in enumerate(runs):
    cfg = json.loads(Path(run, "config.json").read_text())
    before = np.load(Path(run, "probes_init.npy"))[:n]
    after = np.load(Path(run, "probes.npy"))[:n]
    lb, la = before & 1, after & 1
    agree = (la.reshape(n, -1)[:, None, :].astype(int) == flat_cues[None]).mean(-1)   # [n, 5]
    c0 = 0 if b == 0 else n + 1
    for r, imgs in enumerate([before, after, lb * 255, la * 255]):
        for j in range(n):
            ax = fig.add_subplot(gs[r, c0 + j])
            ax.imshow(imgs[j].astype(np.uint8), interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(labels[r], fontsize=8)
            if r == 0 and j == 0:
                ax.set_title(f"{title} (epoch {cfg['best_epoch']})", fontsize=9.5, loc="left", fontweight="bold")
            if r == 3:
                ax.set_xlabel(f"{(lb[j] ^ la[j]).mean():.0%} flipped\nbest cue {agree[j].max():.2f}", fontsize=6.5)
for i in range(len(cues)):
    ax = fig.add_subplot(gs[4, n + 1 + i])
    ax.imshow(cues[i] * 255, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel(f"cue {i}", fontsize=7)
    if i == 0:
        ax.set_ylabel("true cue\nbit-planes", fontsize=8)
fig.savefig(a.out, dpi=200, bbox_inches="tight")
print("saved", a.out)
