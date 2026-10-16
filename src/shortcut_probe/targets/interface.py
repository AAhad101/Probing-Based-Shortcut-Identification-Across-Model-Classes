"""The contract every target model in the zoo follows.

The detector only ever calls `predict_proba` / `predict_log_proba` on uint8 images,
so CNNs, MLPs, the ResNet linear probe and the classical pipelines are
interchangeable. Each target is fully described by (kind, family, num_classes,
hparams, seed); that tuple is stored in meta.json next to the weights.
"""

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from shortcut_probe.data.build import SplitData

IMAGE_SHAPE = (28, 28, 3)
META_FILE = "meta.json"


def check_images(x: np.ndarray) -> None:
    if x.dtype != np.uint8 or x.shape[1:] != IMAGE_SHAPE:
        raise ValueError(f"expected uint8 images [N, 28, 28, 3], got {x.dtype} {x.shape}")


class Target(ABC):
    """A trainable classifier over uint8 RGB images.

    feature_store: optional FeatureStore used by targets with a fixed feature
    extractor (ResNet, HOG) to reuse features across zoo models during fit().
    device: torch device for torch-based targets (ignored by sklearn ones).
    """

    kind: str = ""

    def __init__(self, family: str, num_classes: int, hparams: dict, seed: int,
                 feature_store=None, device=None):
        self.family = family
        self.num_classes = num_classes
        self.hparams = dict(hparams)
        self.seed = seed
        self.feature_store = feature_store
        self.device = device

    @classmethod
    @abstractmethod
    def sample_hparams(cls, family: str, rng: np.random.Generator) -> dict:
        """Random hyperparameters (JSON-serialisable) for one zoo member."""

    @abstractmethod
    def fit(self, train: SplitData, val: SplitData) -> dict:
        """Train on `train` (early stopping / calibration on `val`); return stats."""

    @abstractmethod
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """uint8 [N, 28, 28, 3] -> float32 [N, num_classes] softmax probabilities."""

    def predict_log_proba(self, x: np.ndarray) -> np.ndarray:
        return np.log(np.clip(self.predict_proba(x), 1e-12, None)).astype(np.float32)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)

    @abstractmethod
    def num_params(self) -> int:
        """Number of trained parameters (frozen backbones excluded)."""

    # ------------------------------------------------------------ persistence

    def meta(self) -> dict:
        return {"kind": self.kind, "family": self.family, "num_classes": self.num_classes,
                "hparams": self.hparams, "seed": self.seed}

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / META_FILE).write_text(json.dumps(self.meta(), indent=2))
        self._save_state(path)

    @abstractmethod
    def _save_state(self, path: Path) -> None: ...

    @abstractmethod
    def _load_state(self, path: Path) -> None: ...


def load_target(path: str | Path, **kwargs) -> Target:
    """Rebuild a saved target; kwargs (device, feature_store) go to the constructor."""
    from shortcut_probe.targets.registry import TARGETS

    path = Path(path)
    meta = json.loads((path / META_FILE).read_text())
    target = TARGETS[meta["kind"]](meta["family"], meta["num_classes"], meta["hparams"], meta["seed"], **kwargs)
    target._load_state(path)
    return target
