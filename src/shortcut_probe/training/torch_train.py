"""Minimal supervised training loop shared by the torch targets.

AdamW, cross-entropy, early stopping on validation accuracy (best weights restored).
No augmentation. Mixed precision is fp16 on CUDA only and off by default; never
bf16, whose 8-bit mantissa cannot represent the LSB cue.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, fields

import torch
from torch import nn


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 128
    max_epochs: int = 10
    patience: int = 3
    amp: bool = False

    @classmethod
    def from_hparams(cls, hparams: dict) -> "TrainConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in hparams.items() if k in names})


def _autocast(device: torch.device, amp: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda")


@torch.no_grad()
def predict_logits(net: nn.Module, x: torch.Tensor, transform: Callable, device: torch.device,
                   batch_size: int = 1024, amp: bool = False) -> torch.Tensor:
    """float32 logits on CPU for every row of x."""
    net.eval()
    out = []
    for i in range(0, len(x), batch_size):
        xb = transform(x[i: i + batch_size].to(device))
        with _autocast(device, amp):
            out.append(net(xb).float().cpu())
    return torch.cat(out) if out else torch.empty(0)


def train_classifier(net: nn.Module, x_train: torch.Tensor, y_train: torch.Tensor,
                     x_val: torch.Tensor, y_val: torch.Tensor, transform: Callable,
                     cfg: TrainConfig, device: torch.device, seed: int) -> dict:
    """Train `net` in place. `transform` maps a batch of raw rows (on device) to net input."""
    start = time.perf_counter()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    x_train, y_train = x_train.to(device), y_train.to(device).long()
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()

    best_acc, best_epoch, best_state, bad = -1.0, -1, None, 0
    history = []
    for epoch in range(cfg.max_epochs):
        net.train()
        perm = torch.randperm(len(x_train), generator=gen).to(device)
        total, count = 0.0, 0
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i: i + cfg.batch_size]
            with _autocast(device, cfg.amp):
                loss = loss_fn(net(transform(x_train[idx])).float(), y_train[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(idx)
            count += len(idx)
        val_logits = predict_logits(net, x_val, transform, device, amp=cfg.amp)
        val_acc = (val_logits.argmax(1) == y_val.cpu().long()).float().mean().item()
        history.append({"epoch": epoch, "train_loss": total / count, "val_acc": val_acc})
        if val_acc > best_acc:
            best_acc, best_epoch, bad = val_acc, epoch, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    net.load_state_dict(best_state)
    return {"epochs": len(history), "best_epoch": best_epoch, "best_val_acc": best_acc,
            "history": history, "train_time_s": time.perf_counter() - start}
