"""Spec lists for the pilot stages.

Pilot seeds start at 100 (zoo seeds are 0-19). Each seed uses a different mapping,
(seed - 100) % num_mappings, so the pilot touches several mappings without extra runs.

Stage 1 -- cue-only learnability: can each (family, target) read the cue at all?
  2 families x 5 targets x 3 seeds = 30 models, plus design variants:
    lsb  lr  with HOG features  (tag "hogctrl")  negative control, should stay near chance
    both cnn without input standardisation (tag "nostd")
Stage 2 -- reliance vs rho, to choose the zoo's rho grid per family:
  9 rho values x 2 families x 5 targets x 3 seeds = 270 models.
"""

from shortcut_probe.targets import TARGETS
from shortcut_probe.zoo.spec import ModelSpec

FAMILIES = ("colour", "lsb")
KINDS = tuple(TARGETS)
PILOT_SEEDS = (100, 101, 102)
STAGE2_RHOS = (0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0)
HOG_CONTROL = {"features": "hog_colour", "pixels_per_cell": 7, "orientations": 9, "hist_bins": 4}


def _mapping(seed: int, num_mappings: int) -> int:
    return (seed - PILOT_SEEDS[0]) % num_mappings


def stage1_specs(seeds=PILOT_SEEDS, num_mappings: int = 4) -> list[ModelSpec]:
    specs = []
    for family in FAMILIES:
        for seed in seeds:
            m = _mapping(seed, num_mappings)
            specs += [ModelSpec(family, kind, m, 1.0, seed, cue_only=True) for kind in KINDS]
            specs.append(ModelSpec(family, "cnn", m, 1.0, seed, cue_only=True,
                                   overrides={"standardize": False}, tag="nostd"))
            if family == "lsb":
                specs.append(ModelSpec(family, "lr", m, 1.0, seed, cue_only=True,
                                       overrides=HOG_CONTROL, tag="hogctrl"))
    return specs


def stage2_specs(rhos=STAGE2_RHOS, seeds=PILOT_SEEDS, num_mappings: int = 4) -> list[ModelSpec]:
    return [ModelSpec(family, kind, _mapping(seed, num_mappings), rho, seed)
            for family in FAMILIES for kind in KINDS for rho in rhos for seed in seeds]


STAGES = {1: stage1_specs, 2: stage2_specs}
