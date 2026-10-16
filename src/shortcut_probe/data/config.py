"""Typed view of configs/data.yaml."""

from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "data.yaml"


@dataclass(frozen=True)
class ColourConfig:
    placement: str
    palette: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class LSBConfig:
    pattern: str


@dataclass(frozen=True)
class DataConfig:
    seed: int
    classes: tuple[tuple[int, ...], ...]
    val_per_digit: int
    num_mappings: int
    mnist_dir: Path
    mappings_file: Path
    colour: ColourConfig
    lsb: LSBConfig

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def num_cues(self) -> int:
        return len(self.classes)

    def __post_init__(self):
        digits = [d for group in self.classes for d in group]
        if len(digits) != len(set(digits)) or not all(0 <= d <= 9 for d in digits):
            raise ValueError(f"classes must be disjoint groups of digits 0-9, got {self.classes}")
        if self.colour.placement not in ("foreground", "background"):
            raise ValueError(f"unknown colour placement {self.colour.placement!r}")
        if len(self.colour.palette) < self.num_cues:
            raise ValueError(f"palette has {len(self.colour.palette)} colours, need {self.num_cues}")
        if self.lsb.pattern not in ("random", "stripes"):
            raise ValueError(f"unknown LSB pattern {self.lsb.pattern!r}")
        if not 1 <= self.num_mappings <= self.num_classes:
            raise ValueError(f"num_mappings must be in [1, {self.num_classes}] for mutually deranged mappings")


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path | None = None) -> DataConfig:
    with open(path or DEFAULT_CONFIG) as f:
        raw = yaml.safe_load(f)
    return DataConfig(
        seed=int(raw["seed"]),
        classes=tuple(tuple(int(d) for d in group) for group in raw["classes"]),
        val_per_digit=int(raw["val_per_digit"]),
        num_mappings=int(raw["num_mappings"]),
        mnist_dir=_resolve(raw["mnist_dir"]),
        mappings_file=_resolve(raw["mappings_file"]),
        colour=ColourConfig(
            placement=raw["colour"]["placement"],
            palette=tuple(tuple(int(v) for v in rgb) for rgb in raw["colour"]["palette"]),
        ),
        lsb=LSBConfig(pattern=raw["lsb"]["pattern"]),
    )
