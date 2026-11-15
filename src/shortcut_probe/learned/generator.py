"""Probe sources: modules whose forward() returns k probe images, float [k, 3, 28, 28] in [0, 1].

  direct     the pixels themselves are the parameters (as in MNTD / Universal Litmus Patterns),
             initialised with uniform noise
  generator  ProbeGen (Kahana et al., ICLR 2025): one learned latent code per probe, mapped by a
             shared deep *linear* generator (fully connected layer, then transposed convolutions,
             no activations). Being linear end to end it adds no expressive power over `direct`,
             but gradient descent on the stacked layers is biased towards low-rank, structured
             probes, which is the regulariser.

Targets take uint8 images, so the continuous output is put on the 1/255 grid before it is fed
to a model: `quantise(x, "ste")` rounds in the forward pass and passes the gradient straight
through (training sees exactly the images that are used at test time, which matters for the
LSB cue); `"none"` trains on continuous pixels and only rounds when the probes are exported.
"""

import numpy as np
import torch
from torch import nn

VARIANTS = ("generator", "direct")
QUANTISE = ("ste", "none")
SHAPE = (3, 28, 28)


class DirectProbes(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.pixels = nn.Parameter(torch.rand(k, *SHAPE))

    def forward(self) -> torch.Tensor:
        return self.pixels.clamp(0.0, 1.0)


class LinearGenerator(nn.Module):
    """z [k, latent] -> Linear -> [width, 7, 7] -> `extra_layers` 3x3 ConvT -> ConvT x2 (7 -> 14 -> 28)."""

    def __init__(self, k: int, latent: int = 32, width: int = 64, extra_layers: int = 2):
        super().__init__()
        self.width = width
        self.z = nn.Parameter(torch.randn(k, latent))
        self.fc = nn.Linear(latent, width * 7 * 7)
        layers = [nn.ConvTranspose2d(width, width, 3, padding=1) for _ in range(extra_layers)]
        layers += [nn.ConvTranspose2d(width, width // 2, 4, stride=2, padding=1),
                   nn.ConvTranspose2d(width // 2, SHAPE[0], 4, stride=2, padding=1)]
        self.net = nn.Sequential(*layers)  # no activations anywhere: linear end to end

    def raw(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(self.fc(z).view(len(z), self.width, 7, 7))

    def forward(self) -> torch.Tensor:
        return (0.5 + self.raw(self.z)).clamp(0.0, 1.0)


def make_source(variant: str, k: int, **kwargs) -> nn.Module:
    if variant == "direct":
        return DirectProbes(k)
    if variant == "generator":
        return LinearGenerator(k, **kwargs)
    raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")


def quantise(x: torch.Tensor, mode: str = "ste") -> torch.Tensor:
    """Put [0, 1] values on the uint8 grid ('ste': rounded forward, identity gradient)."""
    if mode == "none":
        return x
    if mode != "ste":
        raise ValueError(f"unknown quantise mode {mode!r}; expected one of {QUANTISE}")
    return x + (torch.round(x * 255.0) / 255.0 - x).detach()


@torch.no_grad()
def to_uint8(x: torch.Tensor) -> np.ndarray:
    """float [k, 3, 28, 28] in [0, 1] -> uint8 [k, 28, 28, 3], the format every target takes."""
    return torch.round(x.clamp(0, 1) * 255.0).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
