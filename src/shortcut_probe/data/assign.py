"""Cue assignment: which cue id each image receives.

Counts are exact (SpuCoMNIST style) rather than per-image coin flips: within each
class, round(rho * n) images get the mapped cue and the remainder is spread as
evenly as possible over the other cues. Positions are then shuffled.
"""

import numpy as np


def _balanced(values: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """n items cycling through `values` in a random order (counts differ by at most 1)."""
    if n == 0:
        return np.empty(0, dtype=np.int64)
    order = rng.permutation(values)
    return np.resize(order, n)


def assign_correlated(labels: np.ndarray, mapping: np.ndarray, rho: float, num_cues: int,
                      rng: np.random.Generator) -> np.ndarray:
    """Per class y: round(rho * n_y) images get mapping[y]; the rest get the other cues evenly.

    rho = 1/num_cues gives a uniform (uninformative) cue; rho = 0 is anti-correlated.
    """
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"rho must be in [0, 1], got {rho}")
    cue = np.empty(len(labels), dtype=np.int64)
    all_cues = np.arange(num_cues)
    for y in np.unique(labels):
        idx = np.flatnonzero(labels == y)
        n = len(idx)
        n_match = int(np.floor(rho * n + 0.5))
        others = all_cues[all_cues != mapping[y]]
        cues_y = np.concatenate([np.full(n_match, mapping[y], dtype=np.int64), _balanced(others, n - n_match, rng)])
        cue[idx] = rng.permutation(cues_y)
    return cue


def assign_uniform(labels: np.ndarray, num_cues: int, rng: np.random.Generator) -> np.ndarray:
    """Every (class, cue) pair equally often: the cue carries no label information."""
    cue = np.empty(len(labels), dtype=np.int64)
    for y in np.unique(labels):
        idx = np.flatnonzero(labels == y)
        cue[idx] = rng.permutation(_balanced(np.arange(num_cues), len(idx), rng))
    return cue


def assign_anticorrelated(labels: np.ndarray, mapping: np.ndarray, num_cues: int,
                          rng: np.random.Generator) -> np.ndarray:
    """Never the mapped cue; the other cues evenly."""
    return assign_correlated(labels, mapping, 0.0, num_cues, rng)
