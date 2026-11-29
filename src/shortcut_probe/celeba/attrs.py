"""CelebA label files: the 40 binary attributes and the official train/val/test partition.

Two layouts are accepted in `data_dir`:
  official   list_attr_celeba.txt (count line, header line, then "000001.jpg -1 1 ...")
             list_eval_partition.txt ("000001.jpg 0")
  Kaggle     list_attr_celeba.csv (image_id,5_o_Clock_Shadow,...) and list_eval_partition.csv
Attributes are stored as 0/1 (official files use -1/1). Partition: 0 train, 1 val, 2 test.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PARTITIONS = {"train": 0, "val": 1, "test": 2}


@dataclass
class AttrTable:
    files: np.ndarray        # [N] image file names, e.g. "000001.jpg"
    names: list[str]         # [40] attribute names
    values: np.ndarray       # [N, 40] uint8 0/1
    partition: np.ndarray    # [N] uint8 0/1/2

    def __len__(self) -> int:
        return len(self.files)

    def column(self, name: str) -> np.ndarray:
        if name not in self.names:
            raise KeyError(f"unknown CelebA attribute {name!r}; known: {', '.join(self.names)}")
        return self.values[:, self.names.index(name)]

    def split_indices(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.partition == PARTITIONS[split])


def _read_attr_txt(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    lines = path.read_text().splitlines()
    names = lines[1].split()
    files, rows = [], []
    for line in lines[2:]:
        parts = line.split()
        if parts:
            files.append(parts[0])
            rows.append([int(v) for v in parts[1:]])
    return files, names, np.asarray(rows, dtype=np.int8)


def _read_attr_csv(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        files, rows = [], []
        for row in reader:
            files.append(row[0])
            rows.append([int(v) for v in row[1:]])
    return files, header[1:], np.asarray(rows, dtype=np.int8)


def _read_partition(data_dir: Path) -> dict[str, int]:
    txt, csv_path = data_dir / "list_eval_partition.txt", data_dir / "list_eval_partition.csv"
    if txt.exists():
        return {p[0]: int(p[1]) for p in (line.split() for line in txt.read_text().splitlines()) if len(p) == 2}
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            reader = csv.reader(f)
            next(reader)
            return {row[0]: int(row[1]) for row in reader}
    raise FileNotFoundError(f"no list_eval_partition.txt/.csv in {data_dir}")


def load_attr_table(data_dir: str | Path) -> AttrTable:
    data_dir = Path(data_dir)
    txt, csv_path = data_dir / "list_attr_celeba.txt", data_dir / "list_attr_celeba.csv"
    if txt.exists():
        files, names, raw = _read_attr_txt(txt)
    elif csv_path.exists():
        files, names, raw = _read_attr_csv(csv_path)
    else:
        raise FileNotFoundError(f"no list_attr_celeba.txt/.csv in {data_dir} (see slurm/celeba/setup_celeba.sh)")
    part = _read_partition(data_dir)
    missing = [f for f in files[:5] if f not in part]
    if missing:
        raise ValueError(f"partition file does not list e.g. {missing}")
    values = (raw > 0).astype(np.uint8)
    partition = np.asarray([part[f] for f in files], dtype=np.uint8)
    return AttrTable(np.asarray(files), names, values, partition)
