"""Differentiable forward passes of frozen zoo targets.

to_diff(target, device) returns a DiffTarget: a module mapping float images [k, 3, 28, 28] in
[0, 1] (values on the 1/255 grid) to logits [k, C], whose log-softmax equals
target.predict_log_proba on the same images as uint8. Its weights never change; only the
gradient with respect to the input is used.

  cnn, mlp         the trained network itself
  resnet_linear    nearest-neighbour upsampling -> frozen backbone -> trained linear head
  lr, svm (raw)    the fitted sklearn pipeline re-expressed in torch (standardise -> linear,
                   or standardise -> Nystroem RBF features -> linear, times the temperature)
  lr, svm (hog_colour)  not differentiable (HOG, histograms): to_diff returns None
"""

import numpy as np
import torch
from torch import nn

from shortcut_probe.targets.interface import Target
from shortcut_probe.targets.resnet_linear import get_extractor, upsample_nearest


class DiffTarget(nn.Module):
    """Frozen, eval-mode module: forward(x) -> logits."""

    def freeze(self) -> "DiffTarget":
        self.eval()
        self.requires_grad_(False)
        return self

    def log_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(self(x).float(), dim=1)


class _Net(DiffTarget):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)


class _ResNetLinear(DiffTarget):
    def __init__(self, head: nn.Module, weights: str, size: int, device):
        super().__init__()
        self.head = head
        self.size = size
        self.backbone = [get_extractor(weights, size, torch.device(device))]  # in a list: shared, never moved

    def forward(self, x):
        ext = self.backbone[0]
        return self.head(ext.net((upsample_nearest(x, self.size) - ext.mean) / ext.std))


def _flat(x: torch.Tensor) -> torch.Tensor:
    """[k, 3, 28, 28] -> [k, 2352] in the order of classical.raw_features (height, width, channel)."""
    return x.permute(0, 2, 3, 1).reshape(len(x), -1)


def _buffer(module: nn.Module, name: str, value) -> None:
    module.register_buffer(name, torch.as_tensor(np.asarray(value), dtype=torch.float32))


class _RawLinear(DiffTarget):
    def __init__(self, model):
        super().__init__()
        scaler, lr = model[0], model[-1]
        for name, v in (("mean", scaler.mean_), ("scale", scaler.scale_), ("coef", lr.coef_),
                        ("intercept", lr.intercept_)):
            _buffer(self, name, v)

    def forward(self, x):
        return ((_flat(x) - self.mean) / self.scale) @ self.coef.T + self.intercept


class _RawNystroemSVM(DiffTarget):
    def __init__(self, model, beta: float):
        super().__init__()
        scaler, nys, svm = model[0], model[1], model[-1]
        for name, v in (("mean", scaler.mean_), ("scale", scaler.scale_), ("components", nys.components_),
                        ("normalization", nys.normalization_), ("coef", svm.coef_),
                        ("intercept", svm.intercept_)):
            _buffer(self, name, v)
        self.gamma, self.beta = float(nys.gamma), float(beta)

    def forward(self, x):
        z = (_flat(x) - self.mean) / self.scale
        d2 = (z * z).sum(1, keepdim=True) + (self.components ** 2).sum(1) - 2.0 * z @ self.components.T
        feats = torch.exp(-self.gamma * d2.clamp_min(0.0)) @ self.normalization.T
        return self.beta * (feats @ self.coef.T + self.intercept)


def to_diff(target: Target, device="cpu") -> DiffTarget | None:
    """Differentiable version of a trained target, or None when it has none."""
    if target.kind in ("cnn", "mlp"):
        out = _Net(target.net)
    elif target.kind == "resnet_linear":
        out = _ResNetLinear(target.head, target.hparams["weights"], target.hparams["size"], device)
    elif target.kind in ("lr", "svm") and target.hparams["features"] == "raw":
        if len(target.model[-1].coef_) != target.num_classes:
            return None  # binary problem: sklearn keeps one score
        out = _RawLinear(target.model) if target.kind == "lr" else _RawNystroemSVM(target.model, target.beta)
    else:
        return None
    return out.freeze()
