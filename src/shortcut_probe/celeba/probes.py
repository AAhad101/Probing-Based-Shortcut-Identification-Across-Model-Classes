"""Fixed probe sets for the CelebA zoo: k uint8 images [S, S, 3] per type, in three knowledge tiers.

  tier 0 (auditor knows nothing about the shortcut)
    noise          uniform random pixels
    smooth         random low-frequency colour fields (7x7 upsampled)
    faces          held-out CelebA faces (probe pool: val images never used by any model)
    faces_noisy    other held-out faces + Gaussian pixel noise (sd 25)
  tier 1 (knows the candidate attributes, not which one is paired with the target)
    faces_attr     faces stratified over all combinations of the candidate attributes
  tier 2 (knows the target and the candidate attributes)
    faces_conflict for each candidate attribute, faces from all four (target, attribute) groups

Faces come only from the probe pool (splits.probe_pool). RNG key 72, sub-key = PROBE_IDS[type]
(never renumber).
"""

import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from shortcut_probe.celeba.attrs import AttrTable
from shortcut_probe.celeba.config import CelebAConfig
from shortcut_probe.celeba.splits import probe_pool
from shortcut_probe.utils.seeding import derive_rng

PROBE_IDS = {"noise": 0, "smooth": 1, "faces": 2, "faces_noisy": 3, "faces_attr": 4, "faces_conflict": 5}
TIERS = {"noise": 0, "smooth": 0, "faces": 0, "faces_noisy": 0, "faces_attr": 1, "faces_conflict": 2}


def _stratified(rng: np.random.Generator, pool: np.ndarray, cells: list[np.ndarray], k: int) -> np.ndarray:
    """k rows spread as evenly as possible over boolean masks `cells` (over `pool`); empty cells are
    skipped and the remainder filled from the largest cells, without repeating a row."""
    cells = [pool[c] for c in cells if c.any()]
    if not cells:
        raise ValueError("no probe-pool images for any stratification cell")
    picked: list[int] = []
    per = max(1, k // len(cells))
    for c in cells:
        picked += rng.choice(c, size=min(per, len(c)), replace=False).tolist()
    rest = np.setdiff1d(np.concatenate(cells), picked)
    if len(picked) < k:
        picked += rng.choice(rest, size=min(k - len(picked), len(rest)), replace=False).tolist()
    picked = np.asarray(picked[:k])
    rng.shuffle(picked)
    return picked


def probe_rows(table: AttrTable, cfg: CelebAConfig, kind: str, k: int) -> np.ndarray | None:
    """Table rows of the faces used by a face probe type (None for synthetic types)."""
    if kind not in PROBE_IDS:
        raise ValueError(f"unknown probe type {kind!r}; expected one of {list(PROBE_IDS)}")
    rng = derive_rng(cfg.seed, 72, PROBE_IDS[kind])
    pool = probe_pool(table, cfg)
    if kind in ("faces", "faces_noisy"):
        return rng.choice(pool, size=min(k, len(pool)), replace=False)
    attrs = np.stack([table.column(a)[pool] for a in cfg.attributes], axis=1)
    if kind == "faces_attr":
        cells = [np.all(attrs == np.array(combo), axis=1)
                 for combo in itertools.product((0, 1), repeat=len(cfg.attributes))]
        return _stratified(rng, pool, cells, k)
    if kind == "faces_conflict":
        y = table.column(cfg.target)[pool]
        cells = [(y == c) & (attrs[:, i] == v) for i in range(len(cfg.attributes)) for c in (0, 1) for v in (0, 1)]
        return _stratified(rng, pool, cells, k)
    return None


def make_probes(table: AttrTable, cfg: CelebAConfig, read_images, kinds=None, k: int | None = None) -> dict:
    """{type: uint8 [k, S, S, 3]}; `read_images(rows)` returns preprocessed images for table rows."""
    k = k or cfg.probe_k
    s = cfg.image_size
    out = {}
    for kind in kinds or cfg.probe_kinds:
        rng = derive_rng(cfg.seed, 72, PROBE_IDS[kind])
        if kind == "noise":
            out[kind] = rng.integers(0, 256, size=(k, s, s, 3), dtype=np.uint8)
        elif kind == "smooth":
            low = torch.as_tensor(rng.uniform(0, 255, size=(k, 3, 7, 7)), dtype=torch.float32)
            up = F.interpolate(low, size=(s, s), mode="bilinear", align_corners=False)
            out[kind] = up.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
        else:
            rows = probe_rows(table, cfg, kind, k)
            imgs = read_images(rows)
            if kind == "faces_noisy":
                noise = derive_rng(cfg.seed, 72, PROBE_IDS[kind], 1).normal(0, 25, size=imgs.shape)
                imgs = np.clip(imgs.astype(np.float64) + noise, 0, 255).round().astype(np.uint8)
            out[kind] = imgs
    return out


def probes_path(cfg: CelebAConfig) -> Path:
    return cfg.out_dir / "probes" / f"probes_k{cfg.probe_k}_s{cfg.seed}.npz"


def save_probes(path: str | Path, probes: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **probes)


def load_probes(path: str | Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
