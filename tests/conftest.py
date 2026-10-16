"""Synthetic stand-in for MNIST so tests run offline and fast."""

from pathlib import Path

import numpy as np
import pytest

from shortcut_probe.data.base import make_base_split
from shortcut_probe.data.build import DatasetBuilder
from shortcut_probe.data.config import ColourConfig, DataConfig, LSBConfig
from shortcut_probe.data.mappings import generate_mappings

PALETTE = ((230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
           (145, 30, 180), (70, 240, 240), (240, 50, 230), (170, 110, 40), (255, 255, 255))


def make_cfg(classes=tuple((d,) for d in range(10)), placement="foreground", pattern="random", num_mappings=4):
    return DataConfig(seed=0, classes=classes, val_per_digit=5, num_mappings=num_mappings,
                      mnist_dir=Path("unused"), mappings_file=Path("unused"),
                      colour=ColourConfig(placement=placement, palette=PALETTE),
                      lsb=LSBConfig(pattern=pattern))


def fake_images(n: int, rng: np.random.Generator) -> np.ndarray:
    """Digit-like images: zero background with a random bright blob."""
    imgs = np.zeros((n, 28, 28), np.uint8)
    imgs[:, 8:20, 10:18] = rng.integers(1, 256, size=(n, 12, 8), dtype=np.uint8)
    return imgs


def make_builder(cfg: DataConfig, n_train=400, n_test=230) -> DatasetBuilder:
    rng = np.random.default_rng(123)
    train_imgs, test_imgs = fake_images(n_train, rng), fake_images(n_test, rng)
    train_digits = (np.arange(n_train) % 10).astype(np.uint8)
    test_digits = (np.arange(n_test) % 10).astype(np.uint8)
    idx = np.arange(n_train)
    base = {
        "train": make_base_split(train_imgs, train_digits, idx[idx % 5 != 0], cfg.classes, "train"),
        "val": make_base_split(train_imgs, train_digits, idx[idx % 5 == 0], cfg.classes, "train"),
        "test": make_base_split(test_imgs, test_digits, np.arange(n_test), cfg.classes, "test"),
    }
    mappings = generate_mappings(cfg.num_classes, cfg.num_mappings, cfg.seed)
    return DatasetBuilder(cfg, base=base, mappings=mappings)


@pytest.fixture
def builder() -> DatasetBuilder:
    return make_builder(make_cfg())
