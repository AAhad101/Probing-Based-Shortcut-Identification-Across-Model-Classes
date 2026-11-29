"""Mappings, rho-controlled subsampling and group-based shortcut metrics for the CelebA zoo.

A mapping is (attribute, direction). For class y the "mapped" attribute value is y (direction +)
or 1 - y (direction -). A training set at strength rho has n/2 images per class, of which
round(rho * n/2) carry the mapped attribute value and the rest the other value, drawn without
replacement from the official partition. Validation subsets are drawn the same way from the val
partition minus the probe pool. Test metrics use the WHOLE official test partition, grouped into
(class, attribute) cells, and weight the per-group accuracies:
  acc_a  = mean over classes of [rho * acc(match) + (1 - rho) * acc(mismatch)]   (as in training)
  acc_b  = mean of the four group accuracies                                     (balanced)
  reliance = acc_a - acc_b  (max 0.5),  worst_group = min group accuracy,
  cue_follow = share of mismatched test images predicted as the class the attribute points to.
Weighting the full test set gives the expected TEST-A/B accuracy without subsampling noise.

RNG keys (utils.seeding): 70 train/val subsets, 74 probe pool.
"""

from dataclasses import dataclass

import numpy as np

from shortcut_probe.celeba.attrs import AttrTable
from shortcut_probe.celeba.config import CelebAConfig
from shortcut_probe.utils.seeding import derive_rng, rho_key

SPLIT_KEYS = {"train": 0, "val": 1}


@dataclass(frozen=True)
class Mapping:
    mapping_id: int
    attribute: str
    attribute_index: int
    direction: int  # +1 or -1

    @property
    def name(self) -> str:
        return f"{'+' if self.direction > 0 else '-'}{self.attribute}"

    def mapped_value(self, y: np.ndarray | int) -> np.ndarray | int:
        """Attribute value that goes with class y under this mapping."""
        return y if self.direction > 0 else 1 - np.asarray(y)


def mappings(cfg: CelebAConfig) -> list[Mapping]:
    return [Mapping(2 * i + (0 if d > 0 else 1), a, i, d) for i, a in enumerate(cfg.attributes) for d in (1, -1)]


def get_mapping(cfg: CelebAConfig, mapping_id: int) -> Mapping:
    return mappings(cfg)[mapping_id]


def probe_pool(table: AttrTable, cfg: CelebAConfig) -> np.ndarray:
    """Val-partition images reserved for probes (never in a val subset)."""
    val = table.split_indices("val")
    rng = derive_rng(cfg.seed, 74)
    return np.sort(rng.choice(val, size=min(cfg.probe_pool, len(val)), replace=False))


def pool(table: AttrTable, cfg: CelebAConfig, split: str) -> np.ndarray:
    """Candidate image indices for a split: train / val (minus probe pool) / test."""
    idx = table.split_indices(split)
    if split == "val":
        idx = np.setdiff1d(idx, probe_pool(table, cfg))
    return idx


def cell_sizes(n: int, rho: float) -> tuple[int, int]:
    """(matched, mismatched) images per class for a subset of n images."""
    per_class = n // 2
    match = int(round(rho * per_class))
    return match, per_class - match


def sample_indices(table: AttrTable, cfg: CelebAConfig, mapping: Mapping, rho: float, seed: int,
                   split: str) -> np.ndarray:
    """Deterministic subset (global row indices, shuffled) for one zoo model's train or val split."""
    n = cfg.n_train if split == "train" else cfg.n_val
    candidates = pool(table, cfg, split)
    y = table.column(cfg.target)[candidates]
    a = table.column(mapping.attribute)[candidates]
    rng = derive_rng(seed, 70, SPLIT_KEYS[split], mapping.mapping_id, rho_key(rho))
    n_match, n_mis = cell_sizes(n, rho)
    chosen = []
    for c in (0, 1):
        mapped = mapping.mapped_value(c)
        for want, size in ((mapped, n_match), (1 - mapped, n_mis)):
            cell = candidates[(y == c) & (a == want)]
            if size > len(cell):
                raise ValueError(f"{split}: mapping {mapping.name} rho {rho}: need {size} images with "
                                 f"{cfg.target}={c}, {mapping.attribute}={want}, only {len(cell)} available")
            if size:
                chosen.append(rng.choice(cell, size=size, replace=False))
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out


def feasibility(table: AttrTable, cfg: CelebAConfig, rhos=None) -> list[dict]:
    """For every mapping x split: images needed at the most demanding rho vs available, and the
    largest even subset size that would still fit. Rows with ok=False break sample_indices."""
    rhos = list(rhos if rhos is not None else sorted(set(cfg.zoo_rhos) | set(cfg.pilot_rhos)))
    rows = []
    for m in mappings(cfg):
        for split, n in (("train", cfg.n_train), ("val", cfg.n_val)):
            candidates = pool(table, cfg, split)
            y, a = table.column(cfg.target)[candidates], table.column(m.attribute)[candidates]
            counts = {(c, v): int(((y == c) & (a == v)).sum()) for c in (0, 1) for v in (0, 1)}
            worst, max_n = None, 10 ** 9
            for rho in rhos:
                n_match, n_mis = cell_sizes(n, rho)
                for c in (0, 1):
                    mv = int(m.mapped_value(c))
                    for v, need, share in ((mv, n_match, rho), (1 - mv, n_mis, 1 - rho)):
                        short = need - counts[(c, v)]
                        if worst is None or short > worst[0]:
                            worst = (short, c, v, rho, need)
                        if share > 0:
                            max_n = min(max_n, 2 * int(counts[(c, v)] / share / 2))
            rows.append({"mapping": m.name, "split": split, "n": n,
                         "counts": {f"target{c}_attr{v}": k for (c, v), k in counts.items()},
                         "worst_cell": {"class": worst[1], "attr": worst[2], "rho": worst[3], "need": worst[4],
                                        "have": counts[(worst[1], worst[2])]},
                         "ok": worst[0] <= 0, "max_n": max_n})
    return rows


def group_accuracy(pred: np.ndarray, y: np.ndarray, a: np.ndarray) -> np.ndarray:
    """[2, 2] accuracy per (class, attribute) group; NaN for an empty group."""
    acc = np.full((2, 2), np.nan)
    for c in (0, 1):
        for v in (0, 1):
            g = (y == c) & (a == v)
            if g.any():
                acc[c, v] = float((pred[g] == y[g]).mean())
    return acc


def shortcut_metrics(pred: np.ndarray, y: np.ndarray, a: np.ndarray, mapping: Mapping, rho: float) -> dict:
    """Metrics of one model's test predictions for its planted attribute (see module docstring)."""
    acc = group_accuracy(pred, y, a)
    match = np.array([acc[c, int(mapping.mapped_value(c))] for c in (0, 1)])
    mis = np.array([acc[c, 1 - int(mapping.mapped_value(c))] for c in (0, 1)])
    acc_a = float(np.mean(rho * match + (1 - rho) * mis))
    acc_b = float(np.nanmean(acc))
    return {"reliance": acc_a - acc_b, "acc_a": acc_a, "acc_b": acc_b,
            "worst_group": float(np.nanmin(acc)), "acc_match": float(match.mean()), "acc_mismatch": float(mis.mean()),
            "cue_follow": float(1 - mis.mean()), "acc_test": float((pred == y).mean()),
            "group_acc": acc.tolist()}


def attribute_reliance(pred: np.ndarray, y: np.ndarray, attrs: dict[str, np.ndarray], rho: float) -> dict:
    """For every candidate attribute (planted or not): reliance at this rho in the direction that
    makes it largest. Shows spill-over onto attributes the model was not trained to rely on."""
    out = {}
    for name, a in attrs.items():
        best = -np.inf
        for d in (1, -1):
            best = max(best, shortcut_metrics(pred, y, a, Mapping(0, name, 0, d), rho)["reliance"])
        out[name] = float(best)
    return out
