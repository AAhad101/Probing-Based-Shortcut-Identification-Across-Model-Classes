"""Learned probes for the CelebA head zoo (post-hoc, 2026-11-30).

Same idea as shortcut_probe.learned (probes trained jointly with a multi-task head, the gradient
going back through the frozen zoo models into the probes), adapted to the CelebA zoo:

* probes are k RGB images at the zoo's input size (224 x 224);
* every head model sits on one of 3 frozen backbones, so one training step runs each backbone once
  on the probes (not once per model): features f_b = backbone_b(x) with no graph, the heads give
  the descriptors, the loss is back-propagated to dLoss/df_b, then each backbone is re-run with a
  graph in chunks of probes and (f_b * dLoss/df_b).sum() is back-propagated into x;
* the head models (lr / svm / mlp, saved as model.npz) are rebuilt as differentiable torch modules
  on their backbone's features (TorchHead), reproducing heads.*.log_proba;
* only the head zoo: fine-tuned weights were not kept (slurm/celeba/finetune.sbatch).

Probe sources (all linear in their parameters, as in learned.generator):
  generator           ProbeGen-style linear generator: latent code per probe -> Linear -> [width, s0, s0]
                      -> 5 transposed convs (x2 each: 7 -> 224), no activations; x = 0.5 + output
  anchored_direct     x = clip(face + eps * tanh(r)), r = per-pixel parameters (start 0: x starts at
                      the anchor faces); anchors = the fixed tier-0 `faces` probes (held-out probe pool)
  anchored_generator  same, r = the generator's raw output
  direct              the pixels themselves (uniform noise start)

RNG key 75 (sub-key = variant id): initialisation and model order.
"""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from shortcut_probe.learned.generator import quantise, to_uint8
from shortcut_probe.learned.train import JointHead, _score
from shortcut_probe.utils.seeding import derive_rng

_KEY = 75
VARIANT_IDS = {"generator": 0, "anchored_direct": 1, "anchored_generator": 2, "direct": 3}
META_KEYS = ("id", "kind", "backbone", "head", "mapping_id", "rho", "seed", "reliance")


# ---------------------------------------------------------------- probe sources

def _levels(size: int, max_levels: int = 5) -> int:
    n = 0
    while n < max_levels and size % 2 ** (n + 1) == 0:
        n += 1
    return n


class FaceGenerator(nn.Module):
    """z [k, latent] -> Linear -> [width, s0, s0] -> n x ConvT(4, s2, p1) (channels halve, last -> 3), no activations."""

    def __init__(self, k: int, size: int, latent: int = 32, width: int = 128):
        super().__init__()
        self.n = _levels(size)
        self.s0, self.width = size // 2 ** self.n, width
        self.z = nn.Parameter(torch.randn(k, latent))
        self.fc = nn.Linear(latent, width * self.s0 * self.s0)
        chans = [max(8, width // 2 ** i) for i in range(self.n)] + [3]
        self.net = nn.Sequential(*[nn.ConvTranspose2d(a, b, 4, stride=2, padding=1) for a, b in zip(chans[:-1], chans[1:])])
        if self.n == 0:
            self.net = nn.Conv2d(width, 3, 1)

    def raw(self) -> torch.Tensor:
        return self.net(self.fc(self.z).view(len(self.z), self.width, self.s0, self.s0))

    def forward(self) -> torch.Tensor:
        return (0.5 + self.raw()).clamp(0.0, 1.0)


class AnchoredFaces(nn.Module):
    """x = clip(base + eps * tanh(r), 0, 1); base uint8 [k, S, S, 3], eps in 1/255 units."""

    def __init__(self, base: np.ndarray, inner: str = "direct", eps: float = 16.0, **gen_kwargs):
        super().__init__()
        b = torch.as_tensor(np.asarray(base), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        self.register_buffer("base", b)
        self.eps, self.inner = float(eps) / 255.0, inner
        if inner == "direct":
            self.pixels = nn.Parameter(torch.zeros_like(b))
        elif inner == "generator":
            self.gen = FaceGenerator(len(b), b.shape[-1], **gen_kwargs)
        else:
            raise ValueError(f"unknown anchored inner source {inner!r} (direct, generator)")

    def forward(self) -> torch.Tensor:
        r = self.pixels if self.inner == "direct" else self.gen.raw()
        return (self.base + self.eps * torch.tanh(r)).clamp(0.0, 1.0)


class DirectFaces(nn.Module):
    def __init__(self, k: int, size: int):
        super().__init__()
        self.pixels = nn.Parameter(torch.rand(k, 3, size, size))

    def forward(self) -> torch.Tensor:
        return self.pixels.clamp(0.0, 1.0)


def make_face_source(variant: str, k: int, size: int, anchors: np.ndarray | None = None, eps: float = 16.0,
                     latent: int = 32, width: int = 128) -> nn.Module:
    if variant == "generator":
        return FaceGenerator(k, size, latent, width)
    if variant == "direct":
        return DirectFaces(k, size)
    if variant.startswith("anchored_"):
        if anchors is None or len(anchors) != k:
            raise ValueError(f"{variant} needs {k} anchor images")
        inner = variant.split("_", 1)[1]
        return AnchoredFaces(anchors, inner, eps, **({"latent": latent, "width": width} if inner == "generator" else {}))
    raise ValueError(f"unknown variant {variant!r}; expected one of {list(VARIANT_IDS)}")


# ---------------------------------------------------------------- differentiable head models

class TorchHead(nn.Module):
    """A saved head (heads.LRHead / SVMHead / MLPHead state) as a torch module: features [k, dim] -> log-probs [k, 2].
    SVM support vectors are gathered from the backbone's feature table at call time (`table`, [N_images, dim])."""

    def __init__(self, head: str, state: dict):
        super().__init__()
        self.head = head
        f32 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))  # noqa: E731
        self.register_buffer("mean", f32(state["mean"]))
        self.register_buffer("scale", f32(state["scale"]))
        if head == "lr":
            self.register_buffer("coef", f32(state["coef"]))
            self.b = float(state["intercept"])
        elif head == "svm":
            self.register_buffer("sv_rows", torch.as_tensor(np.asarray(state["sv_rows"], dtype=np.int64)))
            self.register_buffer("dual", f32(state["dual"]))
            self.b, self.gamma = float(state["b"]), float(state["gamma"])
            self.pa, self.pb = (float(v) for v in state["platt"])
        elif head == "mlp":
            half = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float16))  # noqa: E731  (as saved)
            self.register_buffer("w1", half(state["net.net.0.weight"]))
            self.register_buffer("b1", f32(state["net.net.0.bias"]))
            self.register_buffer("w2", half(state["net.net.2.weight"]))
            self.register_buffer("b2", f32(state["net.net.2.bias"]))
        else:
            raise ValueError(f"unknown head {head!r}")

    def forward(self, f: torch.Tensor, table: torch.Tensor | None = None) -> torch.Tensor:
        xs = (f - self.mean) / self.scale
        if self.head == "lr":
            logit = xs @ self.coef + self.b
        elif self.head == "svm":
            sv = (table[self.sv_rows].float() - self.mean) / self.scale
            d2 = (xs ** 2).sum(1, keepdim=True) + (sv ** 2).sum(1)[None, :] - 2 * xs @ sv.T
            logit = self.pa * (torch.exp(-self.gamma * d2.clamp_min(0)) @ self.dual + self.b) + self.pb
        else:
            h = torch.relu(xs @ self.w1.float().T + self.b1)
            return torch.log_softmax(h @ self.w2.float().T + self.b2, dim=1)
        return torch.stack([nn.functional.logsigmoid(-logit), nn.functional.logsigmoid(logit)], dim=1)


def load_zoo(root: str | Path, seeds, rhos, kinds=None, limit: int = 0, log=print) -> tuple[list[TorchHead], dict]:
    """Torch heads + meta for finished head models under `root` with the given seeds / rho values (/ kinds)."""
    seeds = {int(s) for s in seeds}
    heads, meta = [], {k: [] for k in META_KEYS}
    chosen = []
    for run in sorted(p.parent for p in Path(root).glob("*/metrics.json")):
        rec = json.loads((run / "metrics.json").read_text())
        s = rec["spec"]
        if int(s["seed"]) not in seeds or not any(abs(float(s["rho"]) - r) < 1e-9 for r in rhos):
            continue
        if s["head"] == "ft" or (kinds is not None and s["kind"] not in kinds) or not (run / "model.npz").exists():
            continue
        chosen.append((run, rec))
    if limit and len(chosen) > limit:  # evenly spread over the sorted ids (all kinds), for pilots
        chosen = [chosen[i] for i in np.linspace(0, len(chosen) - 1, limit).round().astype(int)]
    for run, rec in chosen:
        s = rec["spec"]
        with np.load(run / "model.npz") as z:
            heads.append(TorchHead(s["head"], {k: z[k] for k in z.files}))
        meta["id"].append(rec["id"])
        for k in ("kind", "backbone", "head", "mapping_id", "rho", "seed"):
            meta[k].append(s[k])
        meta["reliance"].append(rec["metrics"]["reliance"])
    log(f"  loaded {len(heads)} head models from {root} (seeds {sorted(seeds)})")
    return heads, {k: np.asarray(v) for k, v in meta.items()}


# ---------------------------------------------------------------- training

@dataclass
class CelebALearnConfig:
    variant: str = "generator"
    k: int = 64
    epochs: int = 40
    batch_models: int = 64
    lr: float = 3e-4
    probe_lr: float | None = None
    hidden: int = 128
    weight_decay: float = 1e-2
    lam: float = 1.0
    quantise: str = "ste"
    patience: int = 8
    seed: int = 0
    latent: int = 32
    width: int = 128
    anchor_eps: float = 16.0
    chunk: int = 16              # probes per backbone pass with a graph (GPU memory)


def backbone_features(backbones: dict, x: torch.Tensor, names, chunk: int = 64) -> dict:
    """{name: [k, dim] features} of x (float [k, 3, S, S] in [0, 1]), no graph."""
    with torch.no_grad():
        return {b: torch.cat([backbones[b](x[i:i + chunk] * 255.0).float() for i in range(0, len(x), chunk)])
                for b in names}


def descriptors(heads: list[TorchHead], backbone_of: np.ndarray, feats: dict, tables: dict) -> torch.Tensor:
    """[N, k*2] log-probabilities of every head on precomputed probe features (no graph)."""
    with torch.no_grad():
        return torch.stack([h(feats[b], tables.get(b)).flatten() for h, b in zip(heads, backbone_of)])


def learn_celeba_probes(heads: list[TorchHead], meta: dict, val_heads: list[TorchHead], val_meta: dict,
                        backbones: dict, tables: dict, cfg: CelebALearnConfig, size: int, device="cpu",
                        anchors: np.ndarray | None = None, log=print) -> dict:
    """Train probes + joint head on `heads`, early-stop on `val_heads`. backbones: {name: frozen Backbone on device};
    tables: {name: feature table on device} (SVM support vectors). Heads must already be on `device`."""
    device = torch.device(device)
    rng = derive_rng(cfg.seed, _KEY, VARIANT_IDS[cfg.variant], cfg.k)
    torch.manual_seed(int(rng.integers(2 ** 31)))
    source = make_face_source(cfg.variant, cfg.k, size, anchors, cfg.anchor_eps, cfg.latent, cfg.width).to(device)
    initial = to_uint8(source())
    names = sorted(set(meta["backbone"].tolist()) | set(val_meta["backbone"].tolist()))
    for b in names:
        for p in backbones[b].parameters():
            p.requires_grad_(False)
        backbones[b].eval()

    classes = np.unique(meta["mapping_id"].astype(int))
    y_map = torch.as_tensor(np.searchsorted(classes, meta["mapping_id"].astype(int)), device=device)
    rel = meta["reliance"].astype(np.float64)
    rel_mean, rel_std, rel_range = float(rel.mean()), float(max(rel.std(), 1e-8)), (float(rel.min()), float(rel.max()))
    y_rel = torch.as_tensor((rel - rel_mean) / rel_std, dtype=torch.float32, device=device)

    head = JointHead(cfg.k * 2, cfg.hidden, len(classes)).to(device)
    is_code = lambda n: n.rsplit(".", 1)[-1] in ("z", "pixels")  # noqa: E731
    codes = [p for n, p in source.named_parameters() if is_code(n)]
    shared = [p for n, p in source.named_parameters() if not is_code(n)]
    opt = torch.optim.Adam([{"params": head.parameters(), "weight_decay": cfg.weight_decay},
                            {"params": shared}, {"params": codes, "lr": cfg.probe_lr or cfg.lr}], lr=cfg.lr)
    ce, mse = nn.CrossEntropyLoss(), nn.MSELoss()
    bb_of, val_bb_of = meta["backbone"], val_meta["backbone"]

    history, best, best_epoch, bad = [], None, -1, 0
    best_probes, best_state = initial, None
    for epoch in range(cfg.epochs):
        start = time.perf_counter()
        head.train()
        order = rng.permutation(len(heads))
        total = 0.0
        for i in range(0, len(order), cfg.batch_models):
            idx = order[i: i + cfg.batch_models]
            if len(idx) < 2:
                continue
            x = quantise(source(), cfg.quantise)
            x_leaf = x.detach().requires_grad_(True)
            used = sorted(set(bb_of[idx].tolist()))
            feats = backbone_features(backbones, x_leaf.detach(), used)
            f_leaf = {b: feats[b].requires_grad_(True) for b in used}
            d = torch.stack([heads[j](f_leaf[bb_of[j]], tables.get(bb_of[j])).flatten() for j in idx])
            logits, pred = head(d)
            jdx = torch.as_tensor(idx, device=device)
            loss = ce(logits, y_map[jdx]) + cfg.lam * mse(pred, y_rel[jdx])
            opt.zero_grad(set_to_none=True)
            loss.backward()  # head gradients and dLoss/df_b
            for b in used:
                g = f_leaf[b].grad
                for c in range(0, cfg.k, cfg.chunk):
                    out = backbones[b](x_leaf[c:c + cfg.chunk] * 255.0).float()
                    (out * g[c:c + cfg.chunk]).sum().backward()
            x.backward(x_leaf.grad)
            opt.step()
            total += loss.item() * len(idx)
        row = {"epoch": epoch, "train_loss": total / len(order)}
        x_val = torch.as_tensor(to_uint8(source()), device=device).permute(0, 3, 1, 2).float() / 255.0
        d_val = descriptors(val_heads, val_bb_of, backbone_features(backbones, x_val, names), tables)
        row.update(_score(head, d_val, val_meta, classes, rel_mean, rel_std, rel_range))
        row["seconds"] = time.perf_counter() - start
        history.append(row)
        log(f"  epoch {epoch:3d}  loss {row['train_loss']:.4f}  val mapping {row['mapping_acc']:.3f}  "
            f"within-rho {row['reliance_within_rho']:.3f}  ({row['seconds']:.0f}s)")
        if best is None or row["score"] > best["score"]:
            best, best_epoch, bad = row, epoch, 0
            best_probes = to_uint8(source())
            best_state = {k: v.detach().cpu().clone() for k, v in source.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    return {"probes": best_probes, "initial_probes": initial, "history": history, "best_epoch": best_epoch,
            "best": best, "source_state": best_state, "config": asdict(cfg)}
