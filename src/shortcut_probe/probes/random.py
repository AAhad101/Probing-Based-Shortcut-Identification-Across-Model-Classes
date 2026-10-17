"""Fixed random probe sets: k uint8 images [k, 28, 28, 3] fed through every target.

Probe kinds
  noise   uniform random RGB values in 0-255 (cue-agnostic; random LSBs and colours)
  mnist   clean grayscale digits from the validation split (cue-agnostic)
  cued    validation digits rendered with the family's cue, cue ids cycling 0..C-1
          (uses knowledge of the cue type -> a "known cue" reference, not the
          cue-agnostic baseline)

Validation images are used because they never enter training (only early stopping)
and never enter the reliance labels (computed on the test split). Every probe set is a
deterministic function of (kind, family, k, seed), so it is regenerated, not stored.
"""

import numpy as np

from shortcut_probe.data.build import DatasetBuilder
from shortcut_probe.data.cues import gray_to_rgb
from shortcut_probe.utils.seeding import derive_rng

PROBE_KINDS = ("noise", "mnist", "cued")
CUE_AGNOSTIC = ("noise", "mnist")

# Key used with derive_rng for probe generation.
_KEY_PROBES = 30
_KIND_IDS = {k: i for i, k in enumerate(PROBE_KINDS)}
_FAMILY_IDS = {"colour": 0, "lsb": 1}


def make_probes(kind: str, family: str, k: int, builder: DatasetBuilder, seed: int = 0) -> np.ndarray:
    if kind not in _KIND_IDS:
        raise ValueError(f"unknown probe kind {kind!r}; expected one of {PROBE_KINDS}")
    rng = derive_rng(builder.cfg.seed, _KEY_PROBES, _KIND_IDS[kind], _FAMILY_IDS[family], seed, k)
    if kind == "noise":
        return rng.integers(0, 256, size=(k, 28, 28, 3), dtype=np.uint8)
    images = builder.base_for("val").images
    pick = rng.choice(len(images), size=k, replace=False)
    if kind == "mnist":
        return gray_to_rgb(images[pick])
    cue = np.arange(k) % builder.cfg.num_cues
    return builder.render(family, images[pick], cue)


def make_probe_sets(family: str, k: int, builder: DatasetBuilder, seed: int = 0,
                    kinds=PROBE_KINDS) -> dict[str, np.ndarray]:
    return {kind: make_probes(kind, family, k, builder, seed) for kind in kinds}
