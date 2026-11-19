"""Fitted meta-classifier heads re-expressed as torch modules, so gradients can flow through them.

fit_head(head, hparams, x, y_map, y_rel) fits a head with fixed hyperparameters (as the final
evaluation does) and returns {"mapping": model, "reliance": model} (the same object twice for
the joint head). to_torch(model, head, task) returns a frozen nn.Module that maps a raw
descriptor batch [N, F] (logp features, before scaling) to

    task "mapping"   logits [N, n_mappings] (columns in the order of `classes`)
    task "reliance"  predicted reliance [N] (in label units)

and gives exactly the head's own predictions. Supported: lr (logistic / ridge pipelines),
mlp (sklearn MLPs with one hidden ReLU layer), mtl (multi-task MLP). The forest (rf) is not
differentiable: to_torch returns None (use permutation importance instead).
"""

import warnings

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from torch import nn

from shortcut_probe.detector.meta import JOINT, head_module

DIFFERENTIABLE_HEADS = ("lr", "mlp", "mtl")


def fit_head(head: str, hparams: dict, x: np.ndarray, y_map: np.ndarray, y_rel: np.ndarray, seed: int = 0) -> dict:
    """{"mapping": fitted model, "reliance": fitted model} with fixed hyperparameters."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if head in JOINT:
            model = JOINT[head].build_fixed(hparams["mapping"], seed).fit(x, y_map, y_rel)
            return {"mapping": model, "reliance": model}
        return {task: head_module(task, head).build_fixed(hparams[task], seed).fit(x, y)
                for task, y in (("mapping", y_map), ("reliance", y_rel))}


def _t(v) -> torch.Tensor:
    return torch.as_tensor(np.asarray(v, dtype=np.float64), dtype=torch.float32)


class TorchHead(nn.Module):
    """scale -> layers -> output, with frozen buffers; out_scale / out_shift undo target scaling."""

    def __init__(self, mean, scale, layers: list[tuple[np.ndarray, np.ndarray]], out_scale: float = 1.0,
                 out_shift: float = 0.0, squeeze: bool = False):
        super().__init__()
        self.register_buffer("mean", _t(mean))
        self.register_buffer("scale", _t(scale))
        self.weights = nn.ParameterList([nn.Parameter(_t(w), requires_grad=False) for w, _ in layers])
        self.biases = nn.ParameterList([nn.Parameter(_t(b), requires_grad=False) for _, b in layers])
        self.out_scale, self.out_shift, self.squeeze = float(out_scale), float(out_shift), squeeze

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = (x - self.mean) / self.scale
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w + b
            if i < len(self.weights) - 1:
                h = torch.relu(h)
        h = h * self.out_scale + self.out_shift
        return h.squeeze(1) if self.squeeze else h


def _sk_mlp_layers(mlp) -> list[tuple[np.ndarray, np.ndarray]]:
    if mlp.activation != "relu":
        raise ValueError(f"only ReLU MLPs are supported, got {mlp.activation}")
    return list(zip(mlp.coefs_, mlp.intercepts_))


def _two_columns(w: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """sklearn keeps one score z for two classes; logits [0, z] give the same prediction and softmax."""
    if w.shape[1] != 1:
        return w, b
    return np.concatenate([np.zeros_like(w), w], axis=1), np.concatenate([np.zeros(1), np.atleast_1d(b)])


def to_torch(model, head: str, task: str) -> TorchHead | None:
    """Differentiable copy of a fitted head (None for the forest)."""
    if head == "rf":
        return None
    if head == "mtl":
        net, sc = model.net_, model.scaler_
        body, out = net.body[0], (net.mapping if task == "mapping" else net.reliance)
        layers = [(body.weight.detach().numpy().T, body.bias.detach().numpy()),
                  (out.weight.detach().numpy().T, out.bias.detach().numpy())]
        if task == "mapping":
            return TorchHead(sc.mean_, sc.scale_, layers).eval()
        return TorchHead(sc.mean_, sc.scale_, layers, model.rel_std_, model.rel_mean_, squeeze=True).eval()
    if head == "lr":
        sc, est = model[0], model[-1]
        if task == "mapping":
            return TorchHead(sc.mean_, sc.scale_, [_two_columns(est.coef_.T, est.intercept_)]).eval()
        return TorchHead(sc.mean_, sc.scale_, [(est.coef_.reshape(-1, 1), np.atleast_1d(est.intercept_))],
                         squeeze=True).eval()
    if head == "mlp":
        if task == "mapping":
            sc, mlp = model[0], model[-1]
            layers = _sk_mlp_layers(mlp)
            layers[-1] = _two_columns(*layers[-1])
            return TorchHead(sc.mean_, sc.scale_, layers).eval()
        pipe, ts = model.regressor_, model.transformer_  # TransformedTargetRegressor(StandardScaler)
        sc, mlp = pipe[0], pipe[-1]
        return TorchHead(sc.mean_, sc.scale_, _sk_mlp_layers(mlp), float(ts.scale_[0]), float(ts.mean_[0]),
                         squeeze=True).eval()
    raise ValueError(f"unknown head {head!r}")


def mapping_classes(model, head: str) -> np.ndarray:
    """Mapping id of each logit column."""
    return np.asarray(model.classes_ if head == "mtl" else model[-1].classes_)
