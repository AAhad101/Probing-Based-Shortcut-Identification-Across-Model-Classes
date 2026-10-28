"""Example sheets of every probe type (configs/probes.json), one figure per family.

    .venv/bin/python scripts/show_probes.py --out results/probes --n 10

One row per probe type, labelled with its tier; each image is titled with what varies (cue
id, shape, strength, noise amplitude, grid size). LSB probes look like plain digits, so for
the lsb family every row is followed by its least significant bits (bit set = white).
"""

import argparse
from pathlib import Path

import numpy as np

from shortcut_probe.data import DatasetBuilder
from shortcut_probe.probes import kinds_for, load_probe_config, make_probes

TIER_NAMES = {0: "tier 0 · no knowledge", 1: "tier 1 · knows cue type", 2: "tier 2 · knows the cues"}


def captions(kind: str, n: int, num_cues: int) -> list[str]:
    params = load_probe_config()[kind]["params"]
    i = np.arange(n)
    if kind == "smooth":
        return [f"grid {params['grid_sizes'][j % len(params['grid_sizes'])]}" for j in i]
    if kind == "mnist_noisy":
        return [f"±{params['amplitudes'][j % len(params['amplitudes'])]}" for j in i]
    if kind == "cued":
        return [f"cue {j % num_cues}" for j in i]
    if kind == "cue_only":
        return [f"cue {j % num_cues}" for j in i]
    if kind == "cue_partial":
        s = params["strengths"]
        return [f"cue {j % num_cues} · {int(100 * s[(j // num_cues) % len(s)])}%" for j in i]
    return [""] * n


def sheet(family: str, n: int, builder: DatasetBuilder, out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kinds = kinds_for(family)
    rows = [(kind, False) for kind in kinds]
    if family == "lsb":
        rows = [r for kind in kinds for r in ((kind, False), (kind, True))]
    fig, axes = plt.subplots(len(rows), n, figsize=(1.25 * n + 2.4, 1.35 * len(rows)), squeeze=False)
    spec = load_probe_config()
    for r, (kind, bits) in enumerate(rows):
        x = make_probes(kind, family, None, builder)[:n]
        caps = captions(kind, n, builder.cfg.num_cues)
        for c in range(n):
            ax = axes[r, c]
            img = (x[c] & 1) * 255 if bits else x[c]
            ax.imshow(img.astype(np.uint8), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if caps[c] and not bits:
                ax.set_title(caps[c], fontsize=7)
        label = "  ↳ LSBs" if bits else f"{kind}\n{TIER_NAMES[spec[kind]['tier']]}"
        axes[r, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
    fig.suptitle(f"{family} family — fixed probe types ({spec['noise']['count']} per type per model; first {n} shown)",
                 fontsize=10, y=1.0)
    fig.tight_layout()
    path = out / f"examples_{family}.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results/probes")
    p.add_argument("--n", type=int, default=10, help="examples per probe type")
    p.add_argument("--families", nargs="*", default=["colour", "lsb"])
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    builder = DatasetBuilder()
    for family in args.families:
        print(f"written {sheet(family, args.n, builder, out)}")


if __name__ == "__main__":
    main()
