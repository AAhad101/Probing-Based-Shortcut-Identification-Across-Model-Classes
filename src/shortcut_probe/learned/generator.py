"""Probe sources: modules whose forward() returns k probe images, float [k, 3, 28, 28] in [0, 1].

  direct     the pixels themselves are the parameters (as in MNTD / Universal Litmus Patterns),
             initialised with uniform noise
  generator  ProbeGen (Kahana et al., ICLR 2025): one learned latent code per probe, mapped by a
             shared deep *linear* generator (fully connected layer, then transposed convolutions,
             no activations). Being linear end to end it adds no expressive power over `direct`,
             but gradient descent on the stacked layers is biased towards low-rank, structured
             probes, which is the regulariser. Our 28x28 adaptation (FC + 4 transposed convs).
  anchored_direct / anchored_generator
             each probe = a fixed real (grey) digit + a bounded learned change,
             x = clip(digit + eps * tanh(r) * mask), r = pixels (direct) or the linear generator's raw
             output (generator); r starts at 0 for direct, so probes start exactly at real digits.
             For the raw-pixel RBF SVMs: noise-like probes are so far from every training image (after
             standardisation the almost-always-black background has a tiny scale) that every kernel
             value is 0, the SVM's output is constant and its gradient is exactly 0. Probes kept within
             a few 1/255 of real digits keep the kernel, the output and the gradient alive.
  probegen   the paper's own image generator (arXiv 2410.10811v2, App. C, CIFAR10 Wild Park): the code
             as a 1x1 map, 5 transposed convs that each double the size and halve the channels
             (last one has 16 input channels: 32 -> 128 -> 64 -> 32 -> 16 -> 3, 1 -> 32 px), no
             activations, then the centre 28x28 crop (also linear).

Targets take uint8 images, so the continuous output is put on the 1/255 grid before it is fed
to a model: `quantise(x, "ste")` rounds in the forward pass and passes the gradient straight
through (training sees exactly the images that are used at test time, which matters for the
LSB cue); `"none"` trains on continuous pixels and only rounds when the probes are exported.
"""

import numpy as np
import torch
from torch import nn

VARIANTS = ("generator", "direct", "probegen", "anchored_direct", "anchored_generator")
ANCHOR_MASKS = ("all", "digit")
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


class PaperGenerator(nn.Module):
    """ProbeGen's DCGAN-style deep linear generator: z [k, latent, 1, 1] -> 5x ConvT(4, s2, p1) -> crop 28."""

    def __init__(self, k: int, latent: int = 32, last_width: int = 16, layers: int = 5):
        super().__init__()
        self.z = nn.Parameter(torch.randn(k, latent))
        widths = [latent] + [last_width * 2 ** (layers - 2 - i) for i in range(layers - 1)] + [SHAPE[0]]
        self.net = nn.Sequential(*[nn.ConvTranspose2d(a, b, 4, stride=2, padding=1)
                                   for a, b in zip(widths[:-1], widths[1:])])  # no activations
        self.side = 2 ** layers
        if self.side < SHAPE[1]:
            raise ValueError(f"{layers} layers give {self.side} px < {SHAPE[1]}")

    def raw(self, z: torch.Tensor) -> torch.Tensor:
        x = self.net(z.view(len(z), -1, 1, 1))
        o = (self.side - SHAPE[1]) // 2
        return x[:, :, o:o + SHAPE[1], o:o + SHAPE[2]]

    def forward(self) -> torch.Tensor:
        return (0.5 + self.raw(self.z)).clamp(0.0, 1.0)


class AnchoredProbes(nn.Module):
    """x = clip(base + eps * tanh(r) * mask, 0, 1): fixed real images plus a bounded learned change.

    base: uint8 [k, 28, 28, 3]; eps in pixel units (out of 255); mask "all" (anywhere) or "digit"
    (only where the base image is not black). inner "direct": r = per-pixel parameters (`pixels`,
    start at 0, so x starts at base); "generator": r = LinearGenerator.raw(z) (latent codes `z` +
    shared linear layers)."""

    def __init__(self, base: np.ndarray, inner: str = "direct", eps: float = 2.0, mask: str = "all", **gen_kwargs):
        super().__init__()
        if mask not in ANCHOR_MASKS:
            raise ValueError(f"unknown anchor mask {mask!r}; expected one of {ANCHOR_MASKS}")
        b = torch.as_tensor(np.asarray(base), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        self.register_buffer("base", b)
        self.register_buffer("mask", (b.amax(1, keepdim=True) > 0).float().expand_as(b).clone()
                             if mask == "digit" else torch.ones_like(b))
        self.eps, self.inner = float(eps) / 255.0, inner
        k = len(b)
        if inner == "direct":
            self.pixels = nn.Parameter(torch.zeros(k, *SHAPE))
        elif inner == "generator":
            self.gen = LinearGenerator(k, **gen_kwargs)
        else:
            raise ValueError(f"unknown anchored inner source {inner!r} (direct, generator)")

    def residual(self) -> torch.Tensor:
        r = self.pixels if self.inner == "direct" else self.gen.raw(self.gen.z)
        return self.eps * torch.tanh(r) * self.mask

    def forward(self) -> torch.Tensor:
        return (self.base + self.residual()).clamp(0.0, 1.0)


def make_source(variant: str, k: int, **kwargs) -> nn.Module:
    if variant.startswith("anchored_"):
        base = kwargs.pop("base")
        if len(base) != k:
            raise ValueError(f"{len(base)} anchor images for k = {k} probes")
        return AnchoredProbes(base, variant.split("_", 1)[1], **kwargs)
    if variant == "direct":
        return DirectProbes(k)
    if variant == "generator":
        return LinearGenerator(k, **kwargs)
    if variant == "probegen":
        return PaperGenerator(k, **{key: v for key, v in kwargs.items() if key == "latent"})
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
