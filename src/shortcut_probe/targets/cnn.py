"""Small CNN: [conv3x3 -> BN -> ReLU -> maxpool] x n_blocks, flatten, MLP head.

A flatten head (not global average pooling) keeps spatial position, which the
LSB cue is defined over; GAP would average a fixed bit pattern away.
`standardize` (default on) adds per-pixel input standardisation fitted on the training set,
as in the MLP; without it some seeds never pick up the ±1/255 LSB signal (pilot check).
"""

import numpy as np
import torch
from torch import nn

from shortcut_probe.targets.torch_base import Standardize, TorchTarget, choice, log_uniform, to_unit_float


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int, width: int, n_blocks: int, hidden: int, dropout: float,
                 standardize: bool = False):
        super().__init__()
        self.norm = Standardize((3, 28, 28)) if standardize else nn.Identity()
        layers, c_in, size = [], 3, 28
        for b in range(n_blocks):
            c_out = width * 2 ** b
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2)]
            c_in, size = c_out, size // 2
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c_in * size * size, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):
        return self.head(self.features(self.norm(x)))


class CNNTarget(TorchTarget):
    kind = "cnn"

    @classmethod
    def sample_hparams(cls, family: str, rng: np.random.Generator) -> dict:
        return {
            "width": choice(rng, [16, 32, 64]),
            "n_blocks": choice(rng, [2, 3]),
            "hidden": choice(rng, [64, 128, 256]),
            "dropout": choice(rng, [0.0, 0.25]),
            "standardize": True,
            "lr": log_uniform(rng, 3e-4, 3e-3),
            "weight_decay": choice(rng, [0.0, 1e-4]),
            "batch_size": choice(rng, [128, 256]),
            "max_epochs": 15,
            "patience": 3,
        }

    def build_net(self) -> nn.Module:
        h = self.hparams
        return SmallCNN(self.num_classes, h["width"], h["n_blocks"], h["hidden"], h["dropout"],
                        h.get("standardize", False))

    def prepare(self, x_train: torch.Tensor) -> None:
        if isinstance(self.net.norm, Standardize):
            self.net.norm.fit(to_unit_float(x_train).to(self.device))
