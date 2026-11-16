"""Spec list for the model zoo.

Every seed is crossed with every mapping (unlike the pilot), so a seed's architecture is
never tied to one mapping -- otherwise a detector could predict the mapping by
recognising the architecture.

  ZOO_RHOS   the 5-value grid chosen from the pilot (most even spread of reliance labels)
  EXTRA_RHOS rho = 1.0, trained as an extra level and analysed separately

Full zoo: 2 families x 5 targets x 4 mappings x 6 rho x 20 seeds = 4,800 models
(4,000 on the main grid + 800 at rho = 1.0). Zoo seeds are 0-19; pilot seeds are 100+.

  DEV_SEEDS  0-15: everything about the detector (probes, descriptor variant, head,
             hyperparameters) is developed and compared on these, by leave-one-seed-out CV
  TEST_SEEDS 16-19 (20%, 960 models incl. rho = 1.0): locked test set. Never used for
             training, tuning or choosing a detector; evaluated once, at the end
"""

import numpy as np

from shortcut_probe.data.build import FAMILIES
from shortcut_probe.targets import TARGETS
from shortcut_probe.zoo.spec import ModelSpec

ZOO_RHOS = (0.95, 0.98, 0.99, 0.995, 0.998)
EXTRA_RHOS = (1.0,)
ZOO_SEEDS = tuple(range(20))
TEST_SEEDS = (16, 17, 18, 19)
DEV_SEEDS = tuple(s for s in ZOO_SEEDS if s not in TEST_SEEDS)
KINDS = tuple(TARGETS)


def zoo_specs(seeds=ZOO_SEEDS, families=FAMILIES, kinds=KINDS, rhos=ZOO_RHOS + EXTRA_RHOS,
              num_mappings: int = 4) -> list[ModelSpec]:
    return [ModelSpec(family, kind, m, rho, seed)
            for family in families for kind in kinds for m in range(num_mappings)
            for rho in rhos for seed in seeds]


def is_test_seed(seeds) -> np.ndarray:
    """Boolean mask: which of these zoo seeds belong to the locked test set."""
    return np.isin(np.asarray(seeds).astype(int), TEST_SEEDS)


def shard(specs: list, spec: str) -> list:
    """"i/n" -> every n-th spec starting at i (0 <= i < n): disjoint, together cover all specs."""
    i, n = (int(v) for v in spec.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"shard {spec!r}: need 0 <= i < n")
    return specs[i::n]
