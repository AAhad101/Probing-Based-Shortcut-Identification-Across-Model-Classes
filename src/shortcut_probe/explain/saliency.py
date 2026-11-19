"""Idea 2: which pixels of the learned probes the mapping decision depends on (Grad-CAM-style).

For one frozen zoo model f (a DiffTarget) and a fitted head h (a TorchHead on the logp
descriptor), the chain

    probes x [k, 3, 28, 28] -> log-softmax f(x) [k, C] -> flatten [k*C] -> h -> mapping logits

is differentiable end to end. probe_saliency returns d(log-probability of the predicted mapping)/dx
for every probe pixel: Grad-CAM's back-propagated quantity, with our probe as the image and the
shortcut mapping as the class. The log-probability (logit minus log-sum-exp) is used rather than
the raw logit because logits are only defined up to a shared constant. Nothing is trained: the
model and the head stay frozen.
"""

import numpy as np
import torch

from shortcut_probe.explain.heads import TorchHead
from shortcut_probe.learned.diff_targets import DiffTarget


def to_float(probes: np.ndarray, device="cpu") -> torch.Tensor:
    """uint8 [k, 28, 28, 3] -> float [k, 3, 28, 28] in [0, 1] (on the 1/255 grid)."""
    return torch.as_tensor(probes, device=device).permute(0, 3, 1, 2).float() / 255.0


def probe_saliency(model: DiffTarget, head: TorchHead, probes: np.ndarray, target_col: int | None = None,
                   device="cpu") -> dict:
    """{"grad": float [k, 28, 28, 3] (d log p(mapping) / d pixel, pixels scaled to [0, 1]),
    "col": mapping column explained (default: the predicted one), "logits": [n_mappings]}."""
    head = head.to(device)
    x = to_float(probes, device).requires_grad_(True)
    d = model.to(device).log_proba(x).flatten()[None]
    logits = head(d)[0]
    col = int(logits.argmax()) if target_col is None else int(target_col)
    torch.log_softmax(logits, 0)[col].backward()
    return {"grad": x.grad.permute(0, 2, 3, 1).detach().cpu().numpy().astype(np.float32), "col": col,
            "logits": logits.detach().cpu().numpy()}


def saliency_summary(grad: np.ndarray) -> dict:
    """Per-probe importance (sum of |grad|) and per-pixel maps (|grad| summed over channels)."""
    absg = np.abs(grad)
    return {"per_probe": absg.reshape(len(absg), -1).sum(1), "maps": absg.sum(axis=3)}
