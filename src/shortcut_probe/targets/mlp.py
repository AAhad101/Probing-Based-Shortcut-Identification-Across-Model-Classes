"""MLP on raw pixels (2352 inputs), with optional per-pixel standardisation.

Standardisation (fitted on the training set) is the usual preprocessing for an
MLP on pixels; it also scales near-constant background pixels up, which makes
the LSB cue much easier to pick up. Pilot Stage 2 can compare `standardize`
on vs off.
"""

import numpy as np
import torch
from torch import nn

from shortcut_probe.targets.torch_base import Standardize, TorchTarget, choice, log_uniform, to_unit_float

INPUT_DIM = 28 * 28 * 3


class MLP(nn.Module):
    def __init__(self, num_classes: int, depth: int, width: int, dropout: float, standardize: bool):
        super().__init__()
        self.norm = Standardize((INPUT_DIM,)) if standardize else nn.Identity()
        layers, d = [], INPUT_DIM
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
            d = width
        layers.append(nn.Linear(d, num_classes))
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(self.norm(x.flatten(1)))


class MLPTarget(TorchTarget):
    kind = "mlp"

    @classmethod
    def sample_hparams(cls, family: str, rng: np.random.Generator) -> dict:
        return {
            "depth": choice(rng, [1, 2, 3]),
            "width": choice(rng, [256, 512, 1024]),
            "dropout": choice(rng, [0.0, 0.2]),
            "standardize": True,
            "lr": log_uniform(rng, 3e-4, 2e-3),
            "weight_decay": choice(rng, [0.0, 1e-4]),
            "batch_size": choice(rng, [128, 256]),
            "max_epochs": 15,
            "patience": 3,
        }

    def build_net(self) -> nn.Module:
        h = self.hparams
        return MLP(self.num_classes, h["depth"], h["width"], h["dropout"], h["standardize"])

    def prepare(self, x_train: torch.Tensor) -> None:
        if isinstance(self.net.norm, Standardize):
            self.net.norm.fit(to_unit_float(x_train).flatten(1).to(self.device))
