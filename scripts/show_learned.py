"""Picture sheets of learned probes: before and after training, side by side for several runs.

    .venv/bin/python scripts/show_learned.py results/learned/colour_generator_k64 results/learned/colour_direct_k64
    .venv/bin/python scripts/show_learned.py results/learned/lsb_* --n 16 --out results/learned/probes_lsb.png

For each run directory (from scripts/learn_probes.py): one row of the probes before training
(probes_init.npy) and one row after (probes.npy, best validation epoch). For LSB runs each row
is followed by the least significant bits of the same images (bit set = white, RGB channels
shown as colour), since the LSB part is invisible in the images themselves. The last row of
an LSB run is the bit-plane difference between before and after.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def rows_for(run: Path, n: int) -> list[tuple[str, np.ndarray]]:
    cfg = json.loads((run / "config.json").read_text())
    after = np.load(run / "probes.npy")[:n]
    before = np.load(run / "probes_init.npy")[:n] if (run / "probes_init.npy").exists() else None
    name = f"{cfg['family']} · {cfg['variant']} · k={cfg.get('k', len(after))} · seed {cfg.get('seed', 0)}" + (" · no quant" if cfg.get('quantise') == 'none' else "") + (f" · {cfg['head_layers'] + 1}-layer reader" if cfg.get('head_layers', 1) > 1 else "")
    rows = []
    if before is not None:
        rows.append((f"{name}\nbefore", before))
    rows.append((f"{name}\nafter (epoch {cfg['best_epoch']})", after))
    if cfg["family"] == "lsb":
        rows.append(("LSBs after", (after & 1) * 255))
        if before is not None:
            rows.append(("LSBs changed", ((after & 1) != (before & 1)).astype(np.uint8) * 255))
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--n", type=int, default=12, help="probes shown per row")
    p.add_argument("--out", default=None, help="default: <first run>/probes.png")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for run in args.runs for r in rows_for(Path(run), args.n)]
    n = max(len(imgs) for _, imgs in rows)
    fig, axes = plt.subplots(len(rows), n, figsize=(0.9 * n + 1.6, 1.0 * len(rows)), squeeze=False)
    for ax_row, (label, imgs) in zip(axes, rows):
        for j, ax in enumerate(ax_row):
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j < len(imgs):
                ax.imshow(imgs[j], interpolation="nearest")
        ax_row[0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
    fig.tight_layout(pad=0.3)
    out = Path(args.out or Path(args.runs[0]) / "probes.png")
    fig.savefig(out, dpi=130)
    print(f"written {out}")


if __name__ == "__main__":
    main()
