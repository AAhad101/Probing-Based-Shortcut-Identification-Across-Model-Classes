"""Joint training of probes and a multi-task head, through the frozen targets.

One step, on a batch of B models (the probes are the same for all of them):
  1. probes x = source() on the uint8 grid; descriptor d_i = log-softmax f_i(x) for each model
  2. the head predicts (mapping, reliance) from every d_i;
     loss = cross-entropy(mapping) + lam * squared error(standardised reliance)
  3. the gradient goes back through each frozen model f_i into the probes, and from there into
     the source (generator weights + latent codes, or the pixels)
To keep memory at one model's graph at a time, step 3 is done in two passes: the descriptors
are first computed without a graph and the head is back-propagated to get dLoss/d d_i, then
each model is run again with a graph and (d_i * dLoss/d d_i).sum() is back-propagated.

Validation (models of unseen seeds) uses the exported uint8 probes and scores the mean of
mapping accuracy and within-rho reliance Spearman, as the multi-task head's tuning does; the
probes of the best epoch are kept. Models that are not differentiable are skipped.
"""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from shortcut_probe.detector.meta import mapping_metrics, reliance_metrics
from shortcut_probe.learned.diff_targets import DiffTarget, to_diff
from shortcut_probe.learned.generator import make_source, quantise, to_uint8
from shortcut_probe.probes.descriptor import find_runs
from shortcut_probe.targets import load_target
from shortcut_probe.utils.seeding import derive_rng

# Key used with derive_rng for learned-probe initialisation and model order.
_KEY_LEARNED = 50
_FAMILY_IDS = {"colour": 0, "lsb": 1}
META_KEYS = ("id", "kind", "mapping_id", "rho", "seed", "reliance")


@dataclass
class LearnConfig:
    variant: str = "generator"   # generator (ProbeGen-style, 28x28) | direct (pixels) | probegen (paper's)
    k: int = 64                  # number of probes
    epochs: int = 50
    batch_models: int = 32
    lr: float = 3e-4             # head and generator (ProbeGen's setting)
    probe_lr: float | None = None  # latent codes / pixels; None = lr
    hidden: int = 128            # multi-task head
    head_layers: int = 1         # hidden ReLU layers (ProbeGen's reader: 5 hidden + output = 6 layers, 256)
    lam: float = 1.0
    weight_decay: float = 1e-2   # head only
    quantise: str = "ste"
    patience: int = 10           # epochs without a better validation score
    seed: int = 0
    latent: int = 32             # generator only
    width: int = 64
    extra_layers: int = 2
    anchor_eps: float = 2.0      # anchored_* only: max change from the anchor digit, in 1/255 units
    anchor_mask: str = "all"     # anchored_* only: "all" pixels or only the "digit" (non-black) pixels


def select_runs(root: str | Path, family: str, seeds, kinds=None, rhos=None) -> list[Path]:
    """Run directories under `root` for one family, restricted to seeds / kinds / rho values."""
    seeds, out = set(int(s) for s in seeds), []
    for run in find_runs(root):
        s = json.loads((run / "metrics.json").read_text())["spec"]
        if s["family"] != family or s.get("cue_only") or int(s["seed"]) not in seeds:
            continue
        if kinds is not None and s["kind"] not in kinds:
            continue
        if rhos is not None and not any(abs(s["rho"] - r) < 1e-9 for r in rhos):
            continue
        out.append(run)
    return out


def load_models(run_dirs: list[Path], device="cpu", store_device="cpu") -> tuple[list[DiffTarget], dict, int]:
    """(differentiable models kept on `store_device`, their meta arrays, number skipped)."""
    models, meta, skipped = [], {k: [] for k in META_KEYS}, 0
    for run in run_dirs:
        rec = json.loads((run / "metrics.json").read_text())
        diff = to_diff(load_target(run / "model", device=device), device)
        if diff is None:
            skipped += 1
            continue
        models.append(diff.to(store_device))
        meta["id"].append(rec["id"])
        for key in ("kind", "mapping_id", "rho", "seed"):
            meta[key].append(rec["spec"][key])
        meta["reliance"].append(rec["metrics"]["reliance"])
    return models, {k: np.asarray(v) for k, v in meta.items()}, skipped


class JointHead(nn.Module):
    """descriptor [B, k*C] -> batch-norm (no affine) -> `layers` hidden ReLU layers -> mapping logits, reliance."""

    def __init__(self, n_in: int, hidden: int, n_mappings: int, layers: int = 1):
        super().__init__()
        body = [nn.BatchNorm1d(n_in, eps=1e-3, affine=False)]
        for i in range(layers):
            body += [nn.Linear(n_in if i == 0 else hidden, hidden), nn.ReLU()]
        self.body = nn.Sequential(*body)
        self.mapping = nn.Linear(hidden, n_mappings)
        self.reliance = nn.Linear(hidden, 1)

    def forward(self, d):
        h = self.body(d)
        return self.mapping(h), self.reliance(h).squeeze(1)


@torch.no_grad()
def descriptors(models: list[DiffTarget], x: torch.Tensor, device, store_device="cpu") -> torch.Tensor:
    """[N, k*C] log-probabilities of every model on probes x (no graph)."""
    out = []
    for m in models:
        m.to(device)
        out.append(m.log_proba(x).flatten())
        m.to(store_device)
    return torch.stack(out)


def _score(head: JointHead, d: torch.Tensor, meta: dict, classes: np.ndarray, rel_mean: float, rel_std: float,
           rel_range: tuple[float, float]) -> dict:
    head.eval()
    with torch.no_grad():
        logits, rel = head(d)
    p_map = classes[logits.argmax(1).cpu().numpy()]
    p_rel = np.clip(rel.cpu().numpy().astype(np.float64) * rel_std + rel_mean, *rel_range)
    acc = mapping_metrics(meta["mapping_id"].astype(int), p_map, {})["acc"]
    rel_m = reliance_metrics(meta["reliance"].astype(float), p_rel, meta["rho"], {})
    within = rel_m["spearman_within_rho"]
    return {"mapping_acc": acc, "reliance_within_rho": within, "reliance_spearman": rel_m["spearman"],
            "score": 0.5 * (acc + (0.0 if np.isnan(within) else within))}


def learn_probes(train_models: list[DiffTarget], train_meta: dict, val_models: list[DiffTarget], val_meta: dict,
                 cfg: LearnConfig, family: str, device="cpu", store_device="cpu", log=print,
                 anchors: np.ndarray | None = None) -> dict:
    """anchors: uint8 [k, 28, 28, 3] real images, required by the anchored_* variants.

    Train; returns {"probes": uint8 [k, 28, 28, 3] (best epoch), "initial_probes", "history": [...], "best_epoch", "source_state"}."""
    if not train_models:
        raise ValueError("no differentiable training models")
    device = torch.device(device)
    rng = derive_rng(cfg.seed, _KEY_LEARNED, _FAMILY_IDS[family], cfg.k)
    torch.manual_seed(int(rng.integers(2 ** 31)))
    gen_kwargs = ({"latent": cfg.latent, "width": cfg.width, "extra_layers": cfg.extra_layers}
                  if cfg.variant in ("generator", "anchored_generator")
                  else {"latent": cfg.latent} if cfg.variant == "probegen" else {})
    if cfg.variant.startswith("anchored_"):
        if anchors is None:
            raise ValueError(f"variant {cfg.variant} needs anchor images")
        gen_kwargs.update(base=anchors, eps=cfg.anchor_eps, mask=cfg.anchor_mask)
    source = make_source(cfg.variant, cfg.k, **gen_kwargs).to(device)
    initial_probes = to_uint8(source())

    classes = np.unique(train_meta["mapping_id"].astype(int))
    y_map = torch.as_tensor(np.searchsorted(classes, train_meta["mapping_id"].astype(int)), device=device)
    rel = train_meta["reliance"].astype(np.float64)
    rel_mean, rel_std = float(rel.mean()), float(max(rel.std(), 1e-8))
    rel_range = (float(rel.min()), float(rel.max()))
    y_rel = torch.as_tensor((rel - rel_mean) / rel_std, dtype=torch.float32, device=device)

    with torch.no_grad():
        train_models[0].to(device)
        n_out = train_models[0].log_proba(source()).shape[1]
        train_models[0].to(store_device)
    head = JointHead(cfg.k * n_out, cfg.hidden, len(classes), cfg.head_layers).to(device)
    is_code = lambda n: n.rsplit(".", 1)[-1] in ("z", "pixels")  # noqa: E731  (anchored: gen.z)
    codes = [p for n, p in source.named_parameters() if is_code(n)]
    shared = [p for n, p in source.named_parameters() if not is_code(n)]
    opt = torch.optim.Adam([{"params": head.parameters(), "weight_decay": cfg.weight_decay},
                            {"params": shared},
                            {"params": codes, "lr": cfg.probe_lr or cfg.lr}], lr=cfg.lr)
    ce, mse = nn.CrossEntropyLoss(), nn.MSELoss()

    history, best, best_epoch, bad = [], None, -1, 0
    for epoch in range(cfg.epochs):
        start = time.perf_counter()
        head.train()
        order = rng.permutation(len(train_models))
        total = 0.0
        for i in range(0, len(order), cfg.batch_models):
            idx = order[i: i + cfg.batch_models]
            if len(idx) < 2:  # batch-norm needs two rows
                continue
            batch = [train_models[j].to(device) for j in idx]
            x = quantise(source(), cfg.quantise)
            x_leaf = x.detach().requires_grad_(True)
            with torch.no_grad():
                d = torch.stack([m.log_proba(x_leaf).flatten() for m in batch])
            d.requires_grad_(True)
            logits, pred = head(d)
            jdx = torch.as_tensor(idx, device=device)
            loss = ce(logits, y_map[jdx]) + cfg.lam * mse(pred, y_rel[jdx])
            opt.zero_grad(set_to_none=True)
            loss.backward()  # head gradients and dLoss/d descriptor
            for m, g in zip(batch, d.grad):
                (m.log_proba(x_leaf).flatten() * g).sum().backward()  # accumulates dLoss/dx
                m.to(store_device)
            x.backward(x_leaf.grad)  # into the source
            opt.step()
            total += loss.item() * len(idx)
        row = {"epoch": epoch, "train_loss": total / len(order), "seconds": 0.0}

        x_val = torch.as_tensor(to_uint8(source()), device=device).permute(0, 3, 1, 2).float() / 255.0
        if val_models:
            row.update(_score(head, descriptors(val_models, x_val, device, store_device), val_meta, classes,
                              rel_mean, rel_std, rel_range))
        else:
            row["score"] = -row["train_loss"]
        row["seconds"] = time.perf_counter() - start
        history.append(row)
        log(f"  epoch {epoch:3d}  loss {row['train_loss']:.4f}  " +
            (f"val mapping {row['mapping_acc']:.3f}  within-rho {row['reliance_within_rho']:.3f}  "
             if val_models else "") + f"({row['seconds']:.0f}s)")
        if best is None or row["score"] > best["score"]:
            best, best_epoch, bad = row, epoch, 0
            best_probes = to_uint8(source())
            best_state = {k: v.detach().cpu().clone() for k, v in source.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    return {"probes": best_probes, "initial_probes": initial_probes, "history": history, "best_epoch": best_epoch, "best": best,
            "source_state": best_state, "config": asdict(cfg)}
