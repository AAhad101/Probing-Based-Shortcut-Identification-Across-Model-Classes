"""Linear probe on a frozen ImageNet ResNet-18.

28x28 images are upsampled by an integer factor with nearest-neighbour
interpolation (each pixel becomes a k x k block), so every pixel value -- and its
LSB -- reaches the backbone unchanged; bilinear resizing would blend bits away.
Then ImageNet normalisation, the frozen backbone (eval mode, fp32), and a trained
linear head on the 512-d pooled features. Features for training come from a
FeatureStore when one is given, so the backbone runs once per (image, cue).
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from shortcut_probe.data.build import SplitData
from shortcut_probe.targets.interface import Target, check_images
from shortcut_probe.targets.torch_base import STATE_FILE, Standardize, choice, log_uniform
from shortcut_probe.training import TrainConfig, predict_logits, train_classifier
from shortcut_probe.utils.device import default_device

FEATURE_DIM = 512
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def upsample_nearest(x: torch.Tensor, size: int) -> torch.Tensor:
    """[B, C, 28, 28] -> [B, C, size, size] by pixel replication (size must be a multiple of 28)."""
    if size % 28:
        raise ValueError(f"size must be a multiple of 28, got {size}")
    k = size // 28
    return x.repeat_interleave(k, dim=2).repeat_interleave(k, dim=3)


class ResNetFeatures:
    """Frozen backbone: uint8 [N, 28, 28, 3] -> float32 [N, 512]."""

    def __init__(self, weights: str, size: int, device: torch.device, batch_size: int = 256):
        from torchvision.models import ResNet18_Weights, resnet18

        if weights not in ("imagenet", "random"):
            raise ValueError(f"unknown backbone weights {weights!r}")
        if weights == "random":
            torch.manual_seed(0)  # fixed random backbone (tests / ablation)
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if weights == "imagenet" else None)
        net.fc = nn.Identity()
        self.net = net.to(device).eval().requires_grad_(False)
        self.size, self.device, self.batch_size = size, device, batch_size
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x: np.ndarray) -> np.ndarray:
        check_images(x)
        out = []
        for i in range(0, len(x), self.batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(x[i: i + self.batch_size].transpose(0, 3, 1, 2)))
            xb = upsample_nearest(xb.to(self.device).float() / 255.0, self.size)
            out.append(self.net((xb - self.mean) / self.std).float().cpu())
        return torch.cat(out).numpy() if out else np.empty((0, FEATURE_DIM), np.float32)


_EXTRACTORS: dict[tuple[str, int, str], ResNetFeatures] = {}


def get_extractor(weights: str, size: int, device: torch.device) -> ResNetFeatures:
    """One backbone per (weights, size, device), shared by every target in the process."""
    key = (weights, size, str(device))
    if key not in _EXTRACTORS:
        _EXTRACTORS[key] = ResNetFeatures(weights, size, device)
    return _EXTRACTORS[key]


class ResNetLinearTarget(Target):
    kind = "resnet_linear"

    def __init__(self, family, num_classes, hparams, seed, feature_store=None, device=None):
        super().__init__(family, num_classes, hparams, seed, feature_store, device)
        self.device = torch.device(device) if device is not None else default_device()
        torch.manual_seed(seed)
        self.head = nn.Sequential(Standardize((FEATURE_DIM,)), nn.Linear(FEATURE_DIM, num_classes)).to(self.device)

    @classmethod
    def sample_hparams(cls, family: str, rng: np.random.Generator) -> dict:
        return {
            "weights": "imagenet",
            "size": choice(rng, [112, 224]),
            "lr": log_uniform(rng, 1e-3, 1e-2),
            "weight_decay": log_uniform(rng, 1e-5, 1e-3),
            "batch_size": 256,
            "max_epochs": 30,
            "patience": 5,
        }

    @property
    def extractor(self) -> ResNetFeatures:
        return get_extractor(self.hparams["weights"], self.hparams["size"], self.device)

    def feature_name(self) -> str:
        return f"resnet18_{self.hparams['weights']}_{self.hparams['size']}"

    def features(self, d: SplitData) -> np.ndarray:
        if self.feature_store is not None:
            return self.feature_store.get(self.feature_name(), self.extractor, d)
        return self.extractor(d.x)

    def fit(self, train: SplitData, val: SplitData) -> dict:
        f_train = torch.from_numpy(self.features(train))
        f_val = torch.from_numpy(self.features(val))
        self.head[0].fit(f_train.to(self.device))
        stats = train_classifier(self.head, f_train, torch.from_numpy(train.y), f_val, torch.from_numpy(val.y),
                                 lambda f: f, TrainConfig.from_hparams(self.hparams), self.device, self.seed)
        stats["num_params"] = self.num_params()
        return stats

    def _logits(self, x: np.ndarray) -> torch.Tensor:
        return predict_logits(self.head, torch.from_numpy(self.extractor(x)), lambda f: f, self.device)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return torch.softmax(self._logits(x), 1).numpy()

    def predict_log_proba(self, x: np.ndarray) -> np.ndarray:
        return torch.log_softmax(self._logits(x), 1).numpy()

    def num_params(self) -> int:
        return sum(p.numel() for p in self.head.parameters() if p.requires_grad)

    def _save_state(self, path: Path) -> None:
        torch.save({k: v.cpu() for k, v in self.head.state_dict().items()}, path / STATE_FILE)

    def _load_state(self, path: Path) -> None:
        self.head.load_state_dict(torch.load(path / STATE_FILE, map_location=self.device, weights_only=True))
        self.head.eval()
