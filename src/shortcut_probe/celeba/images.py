"""Reading CelebA images: straight from img_align_celeba.zip (no extraction) or from a folder.

Every image goes through the same preprocessing: centre square crop (178 x 178 for aligned CelebA)
then bilinear resize to `size`, returned as uint8 [size, size, 3]. Backbones normalise internally,
so probes (also uint8 [size, size, 3]) and images share one format.
"""

import io
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def find_image_source(data_dir: str | Path) -> Path:
    """img_align_celeba/ folder if present, else img_align_celeba.zip."""
    data_dir = Path(data_dir)
    folder, zip_path = data_dir / "img_align_celeba", data_dir / "img_align_celeba.zip"
    if folder.is_dir():
        nested = folder / "img_align_celeba"  # Kaggle layout: img_align_celeba/img_align_celeba/*.jpg
        return nested if nested.is_dir() else folder
    if zip_path.exists():
        return zip_path
    raise FileNotFoundError(f"no img_align_celeba/ or img_align_celeba.zip in {data_dir}")


def preprocess(img: Image.Image, size: int) -> np.ndarray:
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    img = img.crop((left, top, left + s, top + s)).resize((size, size), Image.BILINEAR)
    return np.array(img, dtype=np.uint8)  # a writable copy (torch.from_numpy needs one)


class ImageSource:
    """Read images by file name from a folder or a zip. The zip handle is opened lazily per process,
    so one ImageSource can be shared by DataLoader workers."""

    def __init__(self, source: str | Path, size: int = 224):
        self.source, self.size = Path(source), size
        self._zip, self._members = None, None

    def __getstate__(self):
        return {"source": self.source, "size": self.size, "_zip": None, "_members": None}

    def _open_zip(self):
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.source)
            self._members = {Path(n).name: n for n in self._zip.namelist() if n.lower().endswith(".jpg")}
        return self._zip

    def read(self, name: str) -> np.ndarray:
        if self.source.suffix == ".zip":
            zf = self._open_zip()
            if name not in self._members:
                raise KeyError(f"{name} not in {self.source}")
            with zf.open(self._members[name]) as f:
                img = Image.open(io.BytesIO(f.read()))
                return preprocess(img, self.size)
        with Image.open(self.source / name) as img:
            return preprocess(img, self.size)

    def read_many(self, names) -> np.ndarray:
        return np.stack([self.read(n) for n in names]) if len(names) else np.zeros((0, self.size, self.size, 3),
                                                                                 np.uint8)


class CelebAImages(Dataset):
    """(uint8 [S, S, 3] tensor, label, row index) for the given table rows; optional horizontal flip."""

    def __init__(self, source: ImageSource, files: np.ndarray, rows: np.ndarray, labels: np.ndarray | None = None,
                 flip: bool = False, seed: int = 0):
        self.source, self.files, self.rows = source, files, np.asarray(rows)
        self.labels = None if labels is None else np.asarray(labels)
        self.flip, self.seed = flip, seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        row = int(self.rows[i])
        img = self.source.read(str(self.files[row]))
        if self.flip and np.random.random() < 0.5:
            img = img[:, ::-1]
        label = -1 if self.labels is None else int(self.labels[i])
        return torch.from_numpy(np.ascontiguousarray(img)), label, row
