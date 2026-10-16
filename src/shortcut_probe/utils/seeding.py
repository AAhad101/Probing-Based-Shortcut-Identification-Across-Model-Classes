"""Deterministic RNG derivation.

Every random choice in the project is drawn from a generator derived from a base
seed plus a tuple of integer keys, so the same keys always give the same stream
and different keys give independent streams.
"""

import numpy as np


def derive_rng(base_seed: int, *keys: int) -> np.random.Generator:
    """Return an independent generator for (base_seed, *keys)."""
    if any(k < 0 for k in keys):
        raise ValueError(f"keys must be non-negative integers, got {keys}")
    return np.random.default_rng(np.random.SeedSequence(entropy=base_seed, spawn_key=tuple(int(k) for k in keys)))


def rho_key(rho: float) -> int:
    """Integer key for a correlation strength (resolution 1e-6)."""
    return int(round(rho * 1_000_000))
