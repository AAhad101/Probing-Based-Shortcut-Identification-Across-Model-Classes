"""MNIST loading, the fixed train/val split, and digit -> class grouping.

MNIST is downloaded once as raw IDX files and cached as a single .npz; no
torch/torchvision dependency is needed for the data pipeline.
"""

import gzip
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shortcut_probe.utils.seeding import derive_rng

MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

# Key used with derive_rng for the train/val split.
_KEY_VAL_SPLIT = 1


@dataclass(frozen=True)
class BaseSplit:
    """Clean grayscale images for one split, already grouped into classes.

    base_idx indexes into the original MNIST array named by `source`
    ("train" for train/val, "test" for test), so (source, base_idx, cue)
    uniquely identifies a rendered image -- used later for feature caching.
    """

    images: np.ndarray  # uint8 [N, 28, 28]
    digits: np.ndarray  # uint8 [N]
    labels: np.ndarray  # int64 [N], class index
    base_idx: np.ndarray  # int64 [N]
    source: str


def _read_idx(path: Path, magic: int) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    got = int.from_bytes(data[0:4], "big")
    if got != magic:
        raise ValueError(f"{path.name}: bad IDX magic {got}, expected {magic}")
    ndim = magic & 0xFF
    shape = tuple(int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def _download(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        dest = root / name
        if dest.exists():
            continue
        errors = []
        for mirror in MIRRORS:
            tmp = dest.with_suffix(".part")
            try:
                with urllib.request.urlopen(mirror + name, timeout=60) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f)
                tmp.rename(dest)
                break
            except Exception as e:  # try the next mirror
                tmp.unlink(missing_ok=True)
                errors.append(f"{mirror}: {e}")
        else:
            raise RuntimeError(f"could not download {name}:\n  " + "\n  ".join(errors))


def load_mnist(root: Path, download: bool = True) -> dict[str, np.ndarray]:
    """Return raw MNIST arrays: train/test images (uint8 [N,28,28]) and labels."""
    cache = root / "mnist.npz"
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    if download:
        _download(root)
    arrays = {
        "train_images": _read_idx(root / FILES["train_images"], 2051),
        "train_labels": _read_idx(root / FILES["train_labels"], 2049),
        "test_images": _read_idx(root / FILES["test_images"], 2051),
        "test_labels": _read_idx(root / FILES["test_labels"], 2049),
    }
    expected = {"train_images": (60000, 28, 28), "train_labels": (60000,),
                "test_images": (10000, 28, 28), "test_labels": (10000,)}
    for k, shape in expected.items():
        if arrays[k].shape != shape:
            raise ValueError(f"MNIST {k} has shape {arrays[k].shape}, expected {shape}")
    np.savez(cache, **arrays)
    return arrays


def train_val_indices(digits: np.ndarray, val_per_digit: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Stratified, seeded split of the MNIST train set into train and val indices."""
    rng = derive_rng(seed, _KEY_VAL_SPLIT)
    val = []
    for d in range(10):
        idx = np.flatnonzero(digits == d)
        if val_per_digit > len(idx):
            raise ValueError(f"val_per_digit={val_per_digit} exceeds {len(idx)} images of digit {d}")
        val.append(rng.permutation(idx)[:val_per_digit])
    val_idx = np.sort(np.concatenate(val))
    train_idx = np.setdiff1d(np.arange(len(digits)), val_idx)
    return train_idx, val_idx


def digit_to_class_table(classes: tuple[tuple[int, ...], ...]) -> np.ndarray:
    """Lookup table digit -> class index (-1 for digits not used)."""
    table = np.full(10, -1, dtype=np.int64)
    for c, group in enumerate(classes):
        table[list(group)] = c
    return table


def make_base_split(images: np.ndarray, digits: np.ndarray, idx: np.ndarray,
                    classes: tuple[tuple[int, ...], ...], source: str) -> BaseSplit:
    """Select `idx`, map digits to classes and drop digits that belong to no class."""
    labels = digit_to_class_table(classes)[digits[idx]]
    keep = labels >= 0
    idx = idx[keep]
    return BaseSplit(images=images[idx], digits=digits[idx], labels=labels[keep],
                     base_idx=idx.astype(np.int64), source=source)


def load_base(classes: tuple[tuple[int, ...], ...], val_per_digit: int, seed: int,
              mnist_dir: Path, download: bool = True) -> dict[str, BaseSplit]:
    """Clean base splits: {"train", "val", "test"}."""
    raw = load_mnist(mnist_dir, download=download)
    train_idx, val_idx = train_val_indices(raw["train_labels"], val_per_digit, seed)
    test_idx = np.arange(len(raw["test_labels"]))
    return {
        "train": make_base_split(raw["train_images"], raw["train_labels"], train_idx, classes, "train"),
        "val": make_base_split(raw["train_images"], raw["train_labels"], val_idx, classes, "train"),
        "test": make_base_split(raw["test_images"], raw["test_labels"], test_idx, classes, "test"),
    }
