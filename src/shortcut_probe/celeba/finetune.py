"""Fine-tuned subset of the CelebA zoo: a pretrained backbone + a new 2-way linear layer, trained end to end
(or its top blocks) on the model's own rho-correlated training subset.

  resnet50_ft  all layers, SGD (momentum 0.9)  lr ~ logU[3e-4, 3e-3], wd ~ logU[1e-5, 1e-3]
  vit_b16_ft   last `train_blocks` blocks + head, AdamW  lr ~ logU[1e-5, 5e-5], train_blocks in {2, 4}
  tiny_ft      tests only

Both: batch 64, at most `max_epochs` (8) epochs, cosine schedule, horizontal flips, mixed precision on
CUDA; the epoch with the best accuracy on the model's (rho-correlated) val subset is kept, as a
practitioner without group labels would do. Hyperparameters depend only on (kind, seed): RNG key 73.
"""

import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from shortcut_probe.celeba.backbones import Backbone, build_backbone
from shortcut_probe.celeba.images import CelebAImages, ImageSource
from shortcut_probe.utils.seeding import derive_rng

FT_KINDS = {"resnet50_ft": "resnet50", "vit_b16_ft": "vit_b16", "tiny_ft": "tiny"}
FT_IDS = {"resnet50_ft": 0, "vit_b16_ft": 1, "tiny_ft": 2}


def sample_ft_hparams(kind: str, seed: int) -> dict:
    rng = derive_rng(seed, 73, FT_IDS[kind])
    base = {"batch": 64, "max_epochs": 8}
    if kind == "vit_b16_ft":
        return {**base, "optimizer": "adamw", "lr": float(10 ** rng.uniform(-5, np.log10(5e-5))),
                "weight_decay": 0.05, "train_blocks": int(rng.choice([2, 4]))}
    return {**base, "optimizer": "sgd", "lr": float(10 ** rng.uniform(np.log10(3e-4), np.log10(3e-3))),
            "weight_decay": float(10 ** rng.uniform(-5, -3)), "train_blocks": 0}


class FTModel(nn.Module):
    def __init__(self, backbone: Backbone):
        super().__init__()
        self.backbone = backbone
        self.fc = nn.Linear(backbone.dim, 2)

    def forward(self, x):
        return self.fc(self.backbone(x))


def build_ft_model(kind: str, train_blocks: int = 0, pretrained: bool = True) -> FTModel:
    model = FTModel(build_backbone(FT_KINDS[kind], pretrained))
    if train_blocks:  # freeze everything but the last blocks (and the new layer)
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        for block in model.backbone.blocks[-train_blocks:]:
            for p in block.parameters():
                p.requires_grad_(True)
    return model


def _loader(source, files, rows, labels, batch, workers, flip, shuffle, seed):
    ds = CelebAImages(source, files, rows, labels, flip=flip, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers, generator=gen,
                      pin_memory=torch.cuda.is_available(), drop_last=shuffle and len(rows) > batch)


@torch.no_grad()
def predict_logp(model: nn.Module, loader_or_images, device, batch: int = 256) -> np.ndarray:
    """[N, 2] log-probabilities for a DataLoader of (img, label, row) or a uint8 array [N, S, S, 3]."""
    model.eval()
    out = []
    if isinstance(loader_or_images, np.ndarray):
        chunks = (torch.from_numpy(np.ascontiguousarray(loader_or_images[i: i + batch]))
                  for i in range(0, len(loader_or_images), batch))
    else:
        chunks = (x for x, _, _ in loader_or_images)
    for x in chunks:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x).float()
        out.append(torch.log_softmax(logits.double(), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2))


def finetune(kind: str, seed: int, source: ImageSource, files: np.ndarray, train_rows: np.ndarray,
             y_train: np.ndarray, val_rows: np.ndarray, y_val: np.ndarray, device, workers: int = 8,
             pretrained: bool = True, max_epochs: int | None = None, log=print) -> tuple[FTModel, dict]:
    hp = sample_ft_hparams(kind, seed)
    epochs = max_epochs or hp["max_epochs"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_ft_model(kind, hp["train_blocks"], pretrained).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    if hp["optimizer"] == "sgd":
        opt = torch.optim.SGD(params, lr=hp["lr"], momentum=0.9, weight_decay=hp["weight_decay"])
    else:
        opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["weight_decay"])
    train_loader = _loader(source, files, train_rows, y_train, hp["batch"], workers, True, True, seed)
    val_loader = _loader(source, files, val_rows, y_val, 256, workers, False, False, seed)
    steps = max(1, epochs * len(train_loader))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, history = -1.0, None, []
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total, n = 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, n = total + loss.item() * len(y), n + len(y)
        val_acc = float((predict_logp(model, val_loader, device).argmax(1) == y_val).mean())
        history.append({"epoch": epoch, "train_loss": total / max(n, 1), "val_acc": val_acc})
        log(f"    epoch {epoch}: loss {total / max(n, 1):.4f}  val acc {val_acc:.4f}")
        if val_acc > best:
            best = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    stats = {"hparams": hp, "best_val_acc": best, "best_epoch": int(np.argmax([h["val_acc"] for h in history])),
             "history": history, "train_seconds": time.perf_counter() - start}
    return model, stats
