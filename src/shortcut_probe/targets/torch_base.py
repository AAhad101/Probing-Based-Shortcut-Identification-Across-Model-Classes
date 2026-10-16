"""Shared machinery for torch targets (CNN, MLP): uint8 -> float preprocessing,
training via training.train_classifier, batched prediction, state save/load."""

from abc import abstractmethod
from pathlib import Path

import numpy as np
import torch
from torch import nn

from shortcut_probe.data.build import SplitData
from shortcut_probe.targets.interface import Target, check_images
from shortcut_probe.training import TrainConfig, predict_logits, train_classifier
from shortcut_probe.utils.device import default_device

STATE_FILE = "state.pt"


def images_to_tensor(x: np.ndarray) -> torch.Tensor:
    """uint8 [N, 28, 28, 3] numpy -> uint8 [N, 3, 28, 28] tensor (no copy to float yet)."""
    check_images(x)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


def to_unit_float(xb: torch.Tensor) -> torch.Tensor:
    """uint8 -> float32 in [0, 1]. float32 keeps every 1/255 step, so the LSB survives."""
    return xb.float().div_(255.0)


class Standardize(nn.Module):
    """Per-feature (x - mean) / (std + eps) with statistics fitted on training data."""

    def __init__(self, shape: tuple[int, ...], eps: float = 1e-3):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("std", torch.ones(shape))

    @torch.no_grad()
    def fit(self, x: torch.Tensor) -> None:
        x = x.float()
        self.mean.copy_(x.mean(0))
        self.std.copy_(x.std(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (self.std + self.eps)


class TorchTarget(Target):
    """Target whose whole model is a torch module on uint8 images."""

    def __init__(self, family, num_classes, hparams, seed, feature_store=None, device=None):
        super().__init__(family, num_classes, hparams, seed, feature_store, device)
        self.device = torch.device(device) if device is not None else default_device()
        torch.manual_seed(seed)  # deterministic initialisation per zoo seed
        self.net = self.build_net().to(self.device)

    @abstractmethod
    def build_net(self) -> nn.Module:
        """Module mapping float [B, 3, 28, 28] in [0, 1] to logits [B, num_classes]."""

    def prepare(self, x_train: torch.Tensor) -> None:
        """Hook to fit data-dependent layers (e.g. Standardize) before training."""

    def fit(self, train: SplitData, val: SplitData) -> dict:
        x_train, x_val = images_to_tensor(train.x), images_to_tensor(val.x)
        self.prepare(x_train)
        stats = train_classifier(self.net, x_train, torch.from_numpy(train.y), x_val, torch.from_numpy(val.y),
                                 to_unit_float, TrainConfig.from_hparams(self.hparams), self.device, self.seed)
        stats["num_params"] = self.num_params()
        return stats

    def _logits(self, x: np.ndarray) -> torch.Tensor:
        return predict_logits(self.net, images_to_tensor(x), to_unit_float, self.device,
                              amp=bool(self.hparams.get("amp", False)))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return torch.softmax(self._logits(x), 1).numpy()

    def predict_log_proba(self, x: np.ndarray) -> np.ndarray:
        return torch.log_softmax(self._logits(x), 1).numpy()

    def num_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def _save_state(self, path: Path) -> None:
        torch.save({k: v.cpu() for k, v in self.net.state_dict().items()}, path / STATE_FILE)

    def _load_state(self, path: Path) -> None:
        self.net.load_state_dict(torch.load(path / STATE_FILE, map_location=self.device, weights_only=True))
        self.net.eval()


def log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def choice(rng: np.random.Generator, options):
    return options[int(rng.integers(len(options)))]
