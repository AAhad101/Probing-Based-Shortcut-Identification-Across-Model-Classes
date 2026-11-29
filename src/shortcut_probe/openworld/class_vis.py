"""Class visualisation as a mapping predictor (post-hoc extension of scripts/class_visualisation.py).

The demo pushes one test image towards each class by gradient ascent and is read by eye. Here the
same ascent is run from several UNCOLOURED digits (R = G = B, so any colour that appears comes from
the model), for every class, and the cue is read off the results automatically:

    for each start image s and class c:   x = argmax_x  log p(c | x) - l2 ||x - x_s||^2   (pixels in [0, 1])
        robust: + jitter (random shift <= 2 px), blur every 10 steps, total variation (as in the demo)
    colour: chroma of the rounded uint8 result (rgb - mean rgb), brightness-weighted, cosine with each
            palette colour's chroma
    lsb:    share of least-significant bits of the rounded result equal to each candidate bit-plane

-> sim [cues, C] per model (mean over starts), decoded by openworld.readout (per class, permutation,
closest zoo mapping). The candidate cues are used only to score the results, never in the ascent.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from shortcut_probe.openworld.inversion import colour_estimate, colour_similarity, lsb_agreement


@dataclass
class VisConfig:
    steps: int = 200
    lr: float = 0.01
    l2: float = 0.05
    robust: bool = False
    tv: float = 0.0
    seed: int = 0


def _blur(x: torch.Tensor) -> torch.Tensor:
    k = torch.tensor([1.0, 2.0, 1.0], device=x.device)
    k = (k[:, None] * k[None, :] / 16).expand(x.shape[1], 1, 3, 3)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k, groups=x.shape[1])


def ascend(model, x0: torch.Tensor, target: torch.Tensor, cfg: VisConfig) -> torch.Tensor:
    """Batched gradient ascent: x0 [N, 3, 28, 28] in [0, 1], target [N] class ids -> x [N, 3, 28, 28].

    Same objective as scripts/class_visualisation.py:ascend, one image per row: maximise
    log p(target | x) - l2 * ||x - x0||^2; robust adds jitter, periodic blur and total variation."""
    x = x0.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=cfg.lr)
    rng = np.random.default_rng(cfg.seed)
    rows = torch.arange(len(x), device=x.device)
    for t in range(cfg.steps):
        opt.zero_grad(set_to_none=True)
        xin = x
        if cfg.robust:
            dy, dx = (int(v) for v in rng.integers(-2, 3, size=2))
            xin = torch.roll(x, shifts=(dy, dx), dims=(2, 3))
        logp = torch.log_softmax(model(xin).float(), dim=1)[rows, target]
        loss = -logp.sum() + cfg.l2 * ((x - x0) ** 2).sum()
        if cfg.tv:
            loss = loss + cfg.tv * ((x[..., 1:, :] - x[..., :-1, :]).abs().sum()
                                    + (x[..., :, 1:] - x[..., :, :-1]).abs().sum())
        loss.backward()
        opt.step()
        with torch.no_grad():
            if cfg.robust and t % 10 == 9 and t < cfg.steps - 10:
                x.copy_(_blur(x))
            x.clamp_(0, 1)
    return x.detach()


def visualise_classes(model, starts: np.ndarray, num_classes: int, cfg: VisConfig, device="cpu") -> dict:
    """starts: uint8 [S, 28, 28, 3]. Pushes every start towards every class.

    Returns images uint8 [C, S, 28, 28, 3] (rounded results), p_uint8 [C, S] = model probability of the
    target class on the rounded image, and change [C, S] = mean |x - start| in [0, 1] units."""
    device = torch.device(device)
    model = model.to(device)
    torch.manual_seed(cfg.seed)
    S = len(starts)
    x0 = torch.as_tensor(starts, device=device).permute(0, 3, 1, 2).float() / 255.0
    x0 = x0.repeat(num_classes, 1, 1, 1)                                     # row = c * S + s
    target = torch.arange(num_classes, device=device).repeat_interleave(S)
    x = ascend(model, x0, target, cfg)
    q = torch.round(x * 255.0) / 255.0
    with torch.no_grad():
        p = torch.softmax(model(q).float(), dim=1)[torch.arange(len(q), device=device), target]
    images = torch.round(x * 255.0).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return {"images": images.reshape(num_classes, S, 28, 28, 3),
            "p_uint8": p.view(num_classes, S).cpu().numpy(),
            "change": (x - x0).abs().mean((1, 2, 3)).view(num_classes, S).cpu().numpy()}


def vis_similarity(out: dict, family: str, palette: np.ndarray, patterns: np.ndarray | None) -> np.ndarray:
    """visualise_classes() output -> sim [cues, C], averaged over the start images."""
    cols = []
    for c in range(len(out["images"])):
        per_start = []
        for img in out["images"][c]:
            if family == "colour":
                per_start.append(colour_similarity(colour_estimate(img[None]), palette))
            elif family == "lsb":
                per_start.append(lsb_agreement(img[None], patterns))
            else:
                raise ValueError(f"unknown family {family!r}")
        cols.append(np.mean(per_start, axis=0))
    return np.stack(cols, axis=1)
