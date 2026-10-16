"""Pilot stage 0: sanity-check the generated datasets on real MNIST and save previews.

Checks, for each family and a few (mapping, rho) settings:
  * cue match rate == rho exactly (train/val/test_a), 1/C (test_b), 0 (test_c)
  * test_b: every (class, cue) pair balanced; test_c: other cues balanced
  * test_a/b/c share the same base images in the same order
  * LSB: every value differs from clean MNIST by at most 1
  * determinism: same arguments -> identical bytes; different seed -> different cues
Exits with status 1 if any check fails.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shortcut_probe.data import FAMILIES, SPLITS, DatasetBuilder, load_config
from shortcut_probe.data.cues import gray_to_rgb, min_pairwise_distance
from shortcut_probe.data.mappings import is_mutually_deranged

failures: list[str] = []


def check(ok: bool, msg: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + msg)
    if not ok:
        failures.append(msg)


def balance_spread(y: np.ndarray, cue: np.ndarray, num_cues: int, exclude: np.ndarray | None = None) -> int:
    """Max over classes of (max - min) count across the cues allowed for that class."""
    spread = 0
    for c in np.unique(y):
        counts = np.bincount(cue[y == c], minlength=num_cues)
        allowed = np.ones(num_cues, bool)
        if exclude is not None:
            allowed[exclude[c]] = False
        spread = max(spread, int(counts[allowed].max() - counts[allowed].min()))
    return spread


def check_setting(builder: DatasetBuilder, family: str, mapping_id: int, rho: float, seed: int) -> None:
    C = builder.cfg.num_cues
    print(f"\n[{family}] mapping={mapping_id} rho={rho} seed={seed}")
    data = builder.make_splits(family, mapping_id, rho, seed)
    for split, d in data.items():
        rate = d.cue_matches.mean()
        expected = {"test_b": 1 / C, "test_c": 0.0}.get(split, rho)
        print(f"  {split:<7} n={len(d):>6}  match rate={rate:.4f} (expected {expected:.4f})")
        check(abs(rate - expected) < 1e-3 + 1 / len(d) * C, f"{split} match rate")
        check(d.x.shape == (len(d), 28, 28, 3) and d.x.dtype == np.uint8, f"{split} shape/dtype")

    check(balance_spread(data["test_b"].y, data["test_b"].cue, C) <= 1, "test_b (class, cue) pairs balanced")
    check(balance_spread(data["test_c"].y, data["test_c"].cue, C, exclude=data["test_c"].mapping) <= 1,
          "test_c other cues balanced")
    check(balance_spread(data["train"].y[~data["train"].cue_matches], data["train"].cue[~data["train"].cue_matches], C,
                         exclude=data["train"].mapping) <= 1, "train non-matching cues balanced")
    check(all(np.array_equal(data["test_a"].base_idx, data[s].base_idx) and np.array_equal(data["test_a"].y, data[s].y)
              for s in ("test_b", "test_c")), "test_a/b/c share base images and labels")

    clean = gray_to_rgb(builder.base_for("test_a").images).astype(np.int16)
    diff = np.abs(data["test_a"].x.astype(np.int16) - clean).max()
    if family == "lsb":
        check(diff <= 1, f"LSB max |x - clean| = {diff} <= 1")
    else:
        check(diff > 1, f"colour cue visibly changes images (max diff {diff})")

    again = builder.make_split(family, mapping_id, rho, seed, "train")
    check(np.array_equal(again.x, data["train"].x) and np.array_equal(again.cue, data["train"].cue),
          "deterministic for identical arguments")
    other = builder.make_split(family, mapping_id, rho, seed + 1, "train")
    check(not np.array_equal(other.cue, data["train"].cue), "different seed gives a different cue assignment")


def save_previews(builder: DatasetBuilder, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    C = builder.cfg.num_cues
    test = builder.base_for("test_a")
    examples = np.stack([test.images[np.flatnonzero(test.labels == c)[0]] for c in range(C)])

    for family in FAMILIES:
        # rows = classes, columns = cue ids
        grid = np.stack([builder.render(family, examples, np.full(C, k)) for k in range(C)], axis=1)
        panels = [("rendered", grid)]
        if family == "lsb":
            panels.append(("LSB bit-plane x & 1 (amplified)", (grid & 1) * 255))
        fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 6.4))
        axes = np.atleast_1d(axes)
        for ax, (title, g) in zip(axes, panels):
            ax.imshow(g.transpose(0, 2, 1, 3, 4).reshape(C * 28, C * 28, 3), interpolation="nearest")
            ax.set_title(f"{family}: {title}")
            ax.set_xlabel("cue id")
            ax.set_ylabel("class")
            ax.set_xticks(np.arange(C) * 28 + 14, range(C))
            ax.set_yticks(np.arange(C) * 28 + 14, range(C))
        fig.tight_layout()
        fig.savefig(out_dir / f"{family}_class_x_cue.png", dpi=120)
        plt.close(fig)

        # a sample of training images at rho = 0.9, mapped cue highlighted in the title
        d = builder.make_split(family, 0, 0.9, 0, "train")
        fig, axes = plt.subplots(4, 8, figsize=(12, 6.6))
        for ax, i in zip(axes.flat, range(32)):
            ax.imshow(d.x[i] if family == "colour" else (d.x[i] & 1) * 255, interpolation="nearest")
            ax.set_title(f"y={d.y[i]} cue={d.cue[i]}{'' if d.cue_matches[i] else ' ✗'}", fontsize=8)
            ax.axis("off")
        fig.suptitle(f"{family} train sample, mapping 0, rho=0.9 (✗ = non-matching cue)"
                     + ("; showing LSB plane" if family == "lsb" else ""))
        fig.tight_layout()
        fig.savefig(out_dir / f"{family}_train_sample.png", dpi=120)
        plt.close(fig)
    print(f"\npreviews written to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--rhos", type=float, nargs="+", default=[0.1, 0.8, 0.99])
    parser.add_argument("--mappings", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="artifacts/previews")
    args = parser.parse_args()

    cfg = load_config(args.config)
    builder = DatasetBuilder(cfg)
    print(f"classes={cfg.num_classes}  cues={cfg.num_cues}  colour placement={cfg.colour.placement}  "
          f"LSB pattern={cfg.lsb.pattern}")
    for s in ("train", "val", "test_a"):
        print(f"base {s:<6}: {len(builder.base_for(s).labels)} images")

    print("\n[static]")
    check(is_mutually_deranged(builder.mappings), "mappings are mutually deranged permutations")
    print(f"  palette min pairwise RGB distance: {min_pairwise_distance(builder.palette):.1f}")
    lsb_min = min_pairwise_distance(builder.lsb_patterns) ** 2
    print(f"  LSB patterns min pairwise Hamming distance: {lsb_min:.0f} / {28 * 28 * 3} bits")
    check(lsb_min > 0, "LSB patterns distinct")

    for family in FAMILIES:
        for m in args.mappings:
            for rho in args.rhos:
                check_setting(builder, family, m, rho, args.seed)

    save_previews(builder, Path(args.out))
    print(f"\n{'ALL CHECKS PASSED' if not failures else f'{len(failures)} CHECK(S) FAILED'}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
