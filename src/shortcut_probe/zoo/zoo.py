"""Spec list for the model zoo.

Every seed is crossed with every mapping (unlike the pilot), so a seed's architecture is
never tied to one mapping -- otherwise a detector could predict the mapping by
recognising the architecture.

  ZOO_RHOS   the 5-value grid chosen from the pilot (most even spread of reliance labels)
  EXTRA_RHOS rho = 1.0, trained as an extra level and analysed separately

Full zoo: 2 families x 5 targets x 4 mappings x 6 rho x 20 seeds = 4,800 models
(4,000 on the main grid + 800 at rho = 1.0). Zoo seeds are 0-19; pilot seeds are 100+.
"""

from shortcut_probe.data.build import FAMILIES
from shortcut_probe.targets import TARGETS
from shortcut_probe.zoo.spec import ModelSpec

ZOO_RHOS = (0.95, 0.98, 0.99, 0.995, 0.998)
EXTRA_RHOS = (1.0,)
ZOO_SEEDS = tuple(range(20))
KINDS = tuple(TARGETS)


def zoo_specs(seeds=ZOO_SEEDS, families=FAMILIES, kinds=KINDS, rhos=ZOO_RHOS + EXTRA_RHOS,
              num_mappings: int = 4) -> list[ModelSpec]:
    return [ModelSpec(family, kind, m, rho, seed)
            for family in families for kind in kinds for m in range(num_mappings)
            for rho in rhos for seed in seeds]
