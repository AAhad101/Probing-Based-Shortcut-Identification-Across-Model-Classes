"""Dataset construction: make_split(family, mapping_id, rho, seed, split).

Splits:
  train, val  -- MNIST train images, cue correlated with the label at strength rho
  test_a      -- MNIST test images, cue correlated at strength rho (as in training)
  test_b      -- the same test images, cue independent of the label (every pair balanced)
  test_c      -- the same test images, cue never the mapped one (anti-correlated)

reliance = acc(test_a) - acc(test_b); test_c additionally gives the cue-following rate.

The cue assignment depends on (mapping_id, rho, seed, split) but not on the family,
so the colour and LSB datasets for the same arguments share labels and cue ids and
differ only in how the cue is rendered.
"""

from dataclasses import dataclass

import numpy as np

from shortcut_probe.data.assign import assign_anticorrelated, assign_correlated, assign_uniform
from shortcut_probe.data.base import BaseSplit, load_base
from shortcut_probe.data.config import DataConfig, load_config
from shortcut_probe.data.cues import apply_colour, apply_lsb, make_lsb_patterns
from shortcut_probe.data.mappings import load_mappings
from shortcut_probe.utils.seeding import derive_rng, rho_key

FAMILIES = ("colour", "lsb")
SPLITS = ("train", "val", "test_a", "test_b", "test_c")
TEST_SPLITS = ("test_a", "test_b", "test_c")

# Keys used with derive_rng.
_KEY_CUE_ASSIGNMENT = 10
_KEY_CUE_ONLY = 11
_SPLIT_IDS = {s: i for i, s in enumerate(SPLITS)}


@dataclass(frozen=True)
class SplitData:
    x: np.ndarray  # uint8 [N, 28, 28, 3]
    y: np.ndarray  # int64 [N], class index
    cue: np.ndarray  # int64 [N], cue id rendered into x
    digit: np.ndarray  # uint8 [N], original MNIST digit
    base_idx: np.ndarray  # int64 [N], index into MNIST `source` array
    source: str  # "train" or "test"
    family: str
    mapping_id: int
    rho: float
    seed: int
    split: str
    mapping: np.ndarray  # int64 [num_classes], class -> cue under mapping_id

    def __len__(self) -> int:
        return len(self.y)

    @property
    def cue_matches(self) -> np.ndarray:
        """True where the image carries its class's mapped cue."""
        return self.cue == self.mapping[self.y]

    @property
    def cue_class(self) -> np.ndarray:
        """The class each image's cue points to under the mapping (for cue-following rates)."""
        inverse = np.argsort(self.mapping)
        return inverse[self.cue]


class DatasetBuilder:
    """Holds the shared state (base MNIST, mappings, LSB patterns) and renders splits.

    Construct once and call make_split many times; base data is loaded lazily.
    `base` and `mappings` can be injected (tests use synthetic data).
    """

    def __init__(self, cfg: DataConfig | None = None, base: dict[str, BaseSplit] | None = None,
                 mappings: np.ndarray | None = None, download: bool = True):
        self.cfg = cfg or load_config()
        self._base = base
        self._download = download
        self.mappings = (mappings if mappings is not None
                         else load_mappings(self.cfg.mappings_file, self.cfg.num_classes, self.cfg.num_mappings))
        self.palette = np.asarray(self.cfg.colour.palette[: self.cfg.num_cues], dtype=np.uint8)
        self.lsb_patterns = make_lsb_patterns(self.cfg.num_cues, self.cfg.lsb.pattern, self.cfg.seed)

    @property
    def base(self) -> dict[str, BaseSplit]:
        if self._base is None:
            self._base = load_base(self.cfg.classes, self.cfg.val_per_digit, self.cfg.seed,
                                   self.cfg.mnist_dir, download=self._download, dataset=self.cfg.dataset)
        return self._base

    def base_for(self, split: str) -> BaseSplit:
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
        return self.base["test" if split in TEST_SPLITS else split]

    # ------------------------------------------------------------ cues

    def assign_cues(self, mapping_id: int, rho: float, seed: int, split: str) -> np.ndarray:
        """Cue id for every image of `split` (family-independent)."""
        labels = self.base_for(split).labels
        mapping = self.mappings[mapping_id]
        rng = derive_rng(self.cfg.seed, _KEY_CUE_ASSIGNMENT, mapping_id, rho_key(rho), seed, _SPLIT_IDS[split])
        if split == "test_b":
            return assign_uniform(labels, self.cfg.num_cues, rng)
        if split == "test_c":
            return assign_anticorrelated(labels, mapping, self.cfg.num_cues, rng)
        return assign_correlated(labels, mapping, rho, self.cfg.num_cues, rng)

    def render(self, family: str, images: np.ndarray, cue: np.ndarray) -> np.ndarray:
        """Grayscale uint8 [N,28,28] + cue ids -> RGB uint8 [N,28,28,3]."""
        if family == "colour":
            return apply_colour(images, cue, self.palette, self.cfg.colour.placement)
        if family == "lsb":
            return apply_lsb(images, cue, self.lsb_patterns)
        raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")

    # ------------------------------------------------------------ splits

    def _check_args(self, family: str, mapping_id: int) -> None:
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")
        if not 0 <= mapping_id < len(self.mappings):
            raise ValueError(f"mapping_id must be in [0, {len(self.mappings)}), got {mapping_id}")

    def make_split(self, family: str, mapping_id: int, rho: float, seed: int, split: str) -> SplitData:
        self._check_args(family, mapping_id)
        base = self.base_for(split)
        cue = self.assign_cues(mapping_id, rho, seed, split)
        return SplitData(
            x=self.render(family, base.images, cue), y=base.labels, cue=cue, digit=base.digits,
            base_idx=base.base_idx, source=base.source, family=family, mapping_id=mapping_id,
            rho=float(rho), seed=seed, split=split, mapping=self.mappings[mapping_id],
        )

    def make_splits(self, family: str, mapping_id: int, rho: float, seed: int,
                    splits: tuple[str, ...] = SPLITS) -> dict[str, SplitData]:
        return {s: self.make_split(family, mapping_id, rho, seed, s) for s in splits}

    def make_cue_only_split(self, family: str, mapping_id: int, seed: int, split: str) -> SplitData:
        """Pilot stage 1: labels are shuffled relative to the digits, so the shape carries
        no label information, and every image gets its label's mapped cue (rho = 1).
        A model can only exceed chance here by reading the cue."""
        self._check_args(family, mapping_id)
        base = self.base_for(split)
        rng = derive_rng(self.cfg.seed, _KEY_CUE_ONLY, mapping_id, seed, _SPLIT_IDS[split])
        y = rng.permutation(base.labels)
        mapping = self.mappings[mapping_id]
        cue = mapping[y]
        return SplitData(
            x=self.render(family, base.images, cue), y=y, cue=cue, digit=base.digits,
            base_idx=base.base_idx, source=base.source, family=family, mapping_id=mapping_id,
            rho=1.0, seed=seed, split=split, mapping=mapping,
        )


def make_split(family: str, mapping_id: int, rho: float, seed: int, split: str,
               builder: DatasetBuilder | None = None) -> SplitData:
    """Convenience wrapper; pass a shared builder when generating many splits."""
    return (builder or DatasetBuilder()).make_split(family, mapping_id, rho, seed, split)
