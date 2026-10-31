"""Confidence intervals for detector scores by a two-stage (seed, then model) bootstrap.

Models sharing a zoo seed share an architecture, so they are not independent: each replicate
first draws the seeds with replacement, then, inside every drawn (seed, rho) cell, its models
with replacement. Every replicate keeps the design balanced (same number of models per rho),
so within-rho Spearman is computed on fixed blocks. The same replicates are used for every
setting, which makes differences between settings (e.g. logp - entropy) paired.
"""

import numpy as np
from scipy.stats import rankdata


def _cells(seed: np.ndarray, rho: np.ndarray):
    seeds, rhos = np.unique(seed), np.unique(rho)
    cells = {(s, r): np.flatnonzero((seed == s) & (rho == r)) for s in seeds for r in rhos}
    sizes = {r: {len(cells[s, r]) for s in seeds} for r in rhos}
    if any(len(v) != 1 for v in sizes.values()):
        raise ValueError(f"unbalanced design (models per seed and rho differ): {sizes}")
    blocks, start = {}, 0
    for r in rhos:
        n = next(iter(sizes[r])) * len(seeds)
        blocks[float(r)] = slice(start, start + n)
        start += n
    return seeds, rhos, cells, blocks, start


def design_order(seed: np.ndarray, rho: np.ndarray) -> tuple[np.ndarray, dict[float, slice]]:
    """[1, n] indices of every model once, in the block layout (for point estimates)."""
    seeds, rhos, cells, blocks, _ = _cells(seed, rho)
    return np.concatenate([cells[s, r] for r in rhos for s in seeds])[None], blocks


def two_stage_indices(seed: np.ndarray, rho: np.ndarray, n_boot: int, rng: np.random.Generator
                      ) -> tuple[np.ndarray, dict[float, slice]]:
    """[n_boot, n] model indices, and the column block of each rho value."""
    seeds, rhos, cells, blocks, n = _cells(seed, rho)
    idx = np.empty((n_boot, n), dtype=np.int64)
    for b in range(n_boot):
        drawn = rng.choice(seeds, size=len(seeds))
        idx[b] = np.concatenate([rng.choice(cells[s, r], size=len(cells[s, r])) for r in rhos for s in drawn])
    return idx, blocks


def _row_spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman correlation of each row pair ([B, n] arrays); nan for a constant row."""
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra -= ra.mean(1, keepdims=True)
    rb -= rb.mean(1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (ra * rb).sum(1) / den, np.nan)


def replicate_scores(idx: np.ndarray, blocks: dict, map_true: np.ndarray, map_pred: np.ndarray,
                     rel_true: np.ndarray, rel_pred: np.ndarray) -> dict[str, np.ndarray]:
    """Mapping accuracy, reliance Spearman and within-rho Spearman for every replicate row of idx."""
    within = np.stack([_row_spearman(rel_true[idx[:, s]], rel_pred[idx[:, s]]) for s in blocks.values()])
    return {"mapping_acc": (map_true[idx] == map_pred[idx]).mean(1),
            "reliance_spearman": _row_spearman(rel_true[idx], rel_pred[idx]),
            "reliance_within_rho": np.nanmean(within, axis=0)}


def interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the replicate values."""
    a = (1 - level) / 2
    return float(np.nanquantile(values, a)), float(np.nanquantile(values, 1 - a))
