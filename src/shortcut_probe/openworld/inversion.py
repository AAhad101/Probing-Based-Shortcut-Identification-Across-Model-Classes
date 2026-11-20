"""Cue synthesis by trigger inversion through a frozen, differentiable zoo model.

For each class c the model is asked, by gradient descent on the input, what makes it say c. The
images come from a probe source (learned/generator.py): by default the deep linear generator of a
learned-probe run with its trained weights frozen, so its learned image statistics act as the prior
and only the latent codes move ("generator"); "generator_free" also trains the weights; "direct"
optimises raw pixels (no prior). Two modes, by what the auditor is assumed to know:

  free   (tier 0: nothing about the cue) n images per class from the source; maximise log p(c | x).
  stamp  (tier 1: the cue TYPE, as in Neural Cleanse) one pattern per class from the source, applied
         to D clean validation digits of every class the way that cue type is rendered:
           colour: x = intensity * pattern   (recolours the stroke; data/cues.apply_colour foreground)
           lsb:    x = (gray & 0xFE) + bit(pattern)   (bit = STE-rounded pattern)
         and minimise cross-entropy to c over all D digits (flip every digit to c).

All images pass through quantise(.., "ste"), so the model sees exactly the uint8 images that are
scored. The synthesised cue is then compared with the C candidate cues (palette colours / LSB
bit-planes), which are used ONLY for scoring, never during the optimisation:
  colour: cosine similarity of the gray-removed (chroma) colour of the synthesised pixels with each
          palette colour's chroma; free mode weights pixels by brightness, stamp mode by the mean
          digit intensity (where the pattern is visible)
  lsb:    fraction of bits that agree with each candidate bit-plane (0.5 = unrelated)
Per model this gives sim [cues, C]; readout.py decodes it (per class, or as a permutation).
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from shortcut_probe.learned.generator import LinearGenerator, make_source, quantise, to_uint8

MODES = ("free", "stamp")
SOURCES = ("generator", "generator_free", "direct")


@dataclass
class InvertConfig:
    mode: str = "free"
    source: str = "generator"
    n_per_class: int = 8      # free mode: images per class
    n_digits: int = 32        # stamp mode: clean digits each pattern is applied to (all classes)
    steps: int = 200
    lr: float = 0.05          # latent codes / pixels
    gen_lr: float = 3e-4      # generator weights (generator_free only)
    seed: int = 0


def build_source(cfg: InvertConfig, k: int, generator_state: dict | None) -> nn.Module:
    """k images; the generator keeps its trained weights (fresh latent codes) when a state is given."""
    if cfg.source == "direct":
        return make_source("direct", k)
    if cfg.source not in SOURCES:
        raise ValueError(f"unknown source {cfg.source!r}; expected one of {SOURCES}")
    if generator_state is None:
        return make_source("generator", k)
    latent = generator_state["z"].shape[1]
    width = generator_state["fc.weight"].shape[0] // 49
    extra = sum(1 for key in generator_state if key.startswith("net.") and key.endswith(".weight")) - 2
    gen = LinearGenerator(k, latent=latent, width=width, extra_layers=extra)
    gen.load_state_dict({key: v for key, v in generator_state.items() if key != "z"}, strict=False)
    if cfg.source == "generator":
        for name, p in gen.named_parameters():
            p.requires_grad_(name == "z")
    return gen


def _render(mode: str, family: str, x: torch.Tensor, gray: torch.Tensor | None) -> torch.Tensor:
    """Source output -> model input. free: as is. stamp: per-class pattern applied to every digit."""
    if mode == "free":
        return quantise(x)
    # x [C, 3, 28, 28] patterns, gray [D, 1, 28, 28] in [0, 1] (on the 1/255 grid)
    if family == "colour":
        out = gray[None] * x[:, None]                                   # [C, D, 3, 28, 28]
    elif family == "lsb":
        bit = x + (torch.round(x) - x).detach()                          # STE {0, 1}
        g255 = torch.round(gray * 255.0)
        base = (g255 - torch.remainder(g255, 2.0)) / 255.0               # gray & 0xFE
        out = base[None] + bit[:, None] / 255.0
    else:
        raise ValueError(f"unknown family {family!r}")
    return quantise(out.reshape(-1, *out.shape[2:]))


def invert(model, family: str, num_classes: int, cfg: InvertConfig, gray_digits: np.ndarray | None = None,
           generator_state: dict | None = None, device="cpu") -> dict:
    """Synthesise class-driving inputs for one model. Returns uint8 images, the stamp patterns (stamp
    mode), the final mean p(c) per class and (stamp) the flip rate per class on digits of other classes."""
    if cfg.mode not in MODES:
        raise ValueError(f"unknown mode {cfg.mode!r}; expected one of {MODES}")
    device = torch.device(device)
    torch.manual_seed(cfg.seed)
    k = num_classes * cfg.n_per_class if cfg.mode == "free" else num_classes
    source = build_source(cfg, k, generator_state).to(device)
    model = model.to(device)
    gray = digit_labels = None
    if cfg.mode == "stamp":
        if gray_digits is None:
            raise ValueError("stamp mode needs clean digits")
        gray = torch.as_tensor(gray_digits[0][: cfg.n_digits], dtype=torch.float32, device=device)[:, None] / 255.0
        digit_labels = np.asarray(gray_digits[1][: cfg.n_digits])
        target = torch.arange(num_classes, device=device).repeat_interleave(len(gray))
    else:
        target = torch.arange(num_classes, device=device).repeat_interleave(cfg.n_per_class)
    codes = [p for n, p in source.named_parameters() if n in ("z", "pixels") and p.requires_grad]
    weights = [p for n, p in source.named_parameters() if n not in ("z", "pixels") and p.requires_grad]
    groups = [{"params": codes, "lr": cfg.lr}] + ([{"params": weights, "lr": cfg.gen_lr}] if weights else [])
    opt = torch.optim.Adam(groups)
    ce = nn.CrossEntropyLoss()
    for _ in range(cfg.steps):
        x = _render(cfg.mode, family, source(), gray)
        loss = ce(model(x), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        raw = source()
        x = _render(cfg.mode, family, raw, gray)
        p = torch.softmax(model(x).float(), dim=1)
        p_target = p[torch.arange(len(target)), target].view(num_classes, -1).mean(1).cpu().numpy()
        out = {"p_target": p_target, "images": to_uint8(x).reshape(num_classes, -1, 28, 28, 3)}
        if cfg.mode == "stamp":
            pred = p.argmax(1).view(num_classes, -1).cpu().numpy()
            other = digit_labels[None, :] != np.arange(num_classes)[:, None]
            out["flip_rate"] = np.array([(pred[c][other[c]] == c).mean() for c in range(num_classes)])
            out["patterns"] = to_uint8(raw)                                    # [C, 28, 28, 3]
            out["weight"] = gray.mean(0)[0].cpu().numpy()                      # [28, 28] where digits are
    return out


# ------------------------------------------------------------------ comparing with the candidate cues

def _chroma(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    return rgb - rgb.mean(axis=-1, keepdims=True)


def colour_estimate(images: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    """Chroma vector [3] of uint8 images [n, 28, 28, 3]: pixel chroma averaged with weights (default:
    brightness = max channel)."""
    imgs = np.asarray(images, dtype=np.float64)
    w = imgs.max(-1) if weight is None else np.broadcast_to(weight, imgs.shape[:-1])
    c = _chroma(imgs)
    return (c * w[..., None]).sum(axis=tuple(range(c.ndim - 1))) / max(float(w.sum()), 1e-9)


def colour_similarity(estimate: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Cosine similarity of a chroma estimate [3] with every palette colour's chroma -> [cues]."""
    pc = _chroma(palette)
    num = pc @ estimate
    return num / np.maximum(np.linalg.norm(pc, axis=1) * np.linalg.norm(estimate), 1e-12)


def lsb_agreement(images: np.ndarray, patterns: np.ndarray) -> np.ndarray:
    """Mean fraction of LSBs of uint8 images [n, 28, 28, 3] equal to each pattern [cues, 28, 28, 3]."""
    bits = (np.asarray(images) & 1).astype(np.int8)
    pats = np.asarray(patterns).astype(np.int8)
    return np.array([(bits == p[None]).mean() for p in pats])


def cue_similarity(out: dict, family: str, mode: str, palette: np.ndarray, patterns: np.ndarray) -> np.ndarray:
    """invert() output -> sim [cues, C]."""
    cols = []
    for c in range(len(out["images"])):
        if family == "colour":
            if mode == "stamp":
                est = colour_estimate(out["patterns"][c][None], weight=out["weight"][None])
            else:
                est = colour_estimate(out["images"][c])
            cols.append(colour_similarity(est, palette))
        else:
            imgs = out["patterns"][c][None] if mode == "stamp" else out["images"][c]
            if mode == "stamp":  # the pattern's bit is round(pattern / 255)
                imgs = (np.asarray(imgs) >= 128).astype(np.uint8)
            cols.append(lsb_agreement(imgs, patterns))
    return np.stack(cols, axis=1)
