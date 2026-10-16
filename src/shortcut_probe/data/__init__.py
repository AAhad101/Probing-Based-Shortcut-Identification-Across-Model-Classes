"""Shortcut datasets: MNIST with a colour or LSB cue correlated with the label."""

from shortcut_probe.data.build import FAMILIES, SPLITS, DatasetBuilder, SplitData, make_split
from shortcut_probe.data.config import DataConfig, load_config

__all__ = ["FAMILIES", "SPLITS", "DatasetBuilder", "SplitData", "make_split", "DataConfig", "load_config"]
