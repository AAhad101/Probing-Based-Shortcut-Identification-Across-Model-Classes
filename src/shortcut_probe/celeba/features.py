"""Frozen-backbone features for every CelebA image and every probe image.

extract_all runs ONE pass over the images (each JPEG decoded once) and feeds every backbone in
`backbones`, writing float16 [N_images, dim] arrays (row = attribute-table row) to
<out_dir>/features/<backbone>.npy. A finished file is never recomputed; a partial run writes to
<backbone>.partial.npy and is renamed only when complete. Probe features go to
<out_dir>/features/probes_<backbone>_k<k>_s<seed>.npz ({probe type: [k, dim]}).
"""

import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from shortcut_probe.celeba.config import CelebAConfig
from shortcut_probe.celeba.images import CelebAImages, ImageSource


def feature_path(cfg: CelebAConfig, backbone: str) -> Path:
    return cfg.out_dir / "features" / f"{backbone}.npy"


def probe_feature_path(cfg: CelebAConfig, backbone: str) -> Path:
    return cfg.out_dir / "features" / f"probes_{backbone}_k{cfg.probe_k}_s{cfg.seed}.npz"


@torch.no_grad()
def embed(backbone: torch.nn.Module, images: np.ndarray, device, batch: int = 128) -> np.ndarray:
    """Features of in-memory uint8 images [N, S, S, 3] (probes)."""
    backbone = backbone.to(device).eval()
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(np.ascontiguousarray(images[i: i + batch])).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(backbone(x).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


@torch.no_grad()
def extract_all(source: ImageSource, files: np.ndarray, backbones: dict, paths: dict, device,
                batch: int = 256, workers: int = 8, log=print) -> None:
    """One pass over all images -> features for every backbone (see module docstring)."""
    todo = {name: bb for name, bb in backbones.items() if not Path(paths[name]).exists()}
    if not todo:
        log("features: all requested backbones already done")
        return
    n = len(files)
    outs = {}
    for name, bb in todo.items():
        Path(paths[name]).parent.mkdir(parents=True, exist_ok=True)
        outs[name] = np.lib.format.open_memmap(_partial(paths[name]), mode="w+", dtype=np.float16, shape=(n, bb.dim))
        bb.to(device).eval()
    loader = DataLoader(CelebAImages(source, files, np.arange(n)), batch_size=batch, num_workers=workers,
                        pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    start, done = time.perf_counter(), 0
    for x, _, rows in loader:
        x = x.to(device, non_blocking=True)
        rows = rows.numpy()
        for name, bb in todo.items():
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                outs[name][rows] = bb(x).float().cpu().numpy().astype(np.float16)
        done += len(rows)
        if done % (batch * 40) < batch or done == n:
            rate = done / max(time.perf_counter() - start, 1e-9)
            log(f"  features: {done}/{n} images ({rate:.0f} img/s, {(n - done) / max(rate, 1e-9) / 60:.1f} min left)")
    for name in todo:
        outs[name].flush()
        del outs[name]
        Path(_partial(paths[name])).rename(paths[name])
        log(f"features: wrote {paths[name]}")


def _partial(path) -> str:
    p = Path(path)
    return str(p.with_name(p.stem + ".partial.npy"))


def save_probe_features(path: str | Path, feats: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **feats)


def load_probe_features(path: str | Path) -> dict:
    with np.load(path) as z:
        return {k: z[k].astype(np.float32) for k in z.files}


def load_features(path: str | Path) -> np.ndarray:
    """Memory-mapped float16 [N_images, dim] (shared between worker processes)."""
    return np.load(path, mmap_mode="r")
