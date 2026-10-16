"""Cache of fixed-extractor features (ResNet, HOG) shared across zoo models.

A rendered image is identified by (family, source, base_idx, cue), and a fixed
extractor gives the same features for it in every zoo model, so each one is
computed once. Tables are [num_cues, n_source, F] float32 with a `filled` mask,
grown on demand and optionally persisted under `root/<name>/<family>_<source>.npz`.

Several processes may share a root: saves are atomic (write + rename), so the worst
case is a process overwriting rows another one added, which are then recomputed
later. To avoid that waste, fill the cache in one process first
(`zoo.precompute.precompute_features`) before launching parallel zoo jobs.
"""

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np

from shortcut_probe.data.build import SplitData


class FeatureStore:
    """autosave=True writes a table to disk whenever it gains rows; with autosave=False
    call flush() at the end (bulk precomputation)."""

    def __init__(self, root: str | Path | None = None, autosave: bool = True):
        self.root = Path(root) if root is not None else None
        self.autosave = autosave
        self._tables: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] = {}
        self._dirty: set[tuple[str, str, str]] = set()

    def flush(self) -> None:
        for key in sorted(self._dirty):
            self._save(key)
        self._dirty.clear()

    def get(self, name: str, extract: Callable[[np.ndarray], np.ndarray], d: SplitData) -> np.ndarray:
        """Features for every image of `d`, computing (and caching) only the missing ones."""
        key = (name, d.family, d.source)
        feats, filled = self._table(key)
        need_cue = int(d.cue.max()) + 1
        need_n = int(d.base_idx.max()) + 1
        missing = np.ones(len(d), bool)
        if feats is not None and feats.shape[0] >= need_cue and feats.shape[1] >= need_n:
            missing = ~filled[d.cue, d.base_idx]
        if missing.any():
            new = np.asarray(extract(d.x[missing]), dtype=np.float32)
            feats, filled = self._grow(feats, filled, need_cue, need_n, new.shape[1])
            feats[d.cue[missing], d.base_idx[missing]] = new
            filled[d.cue[missing], d.base_idx[missing]] = True
            self._tables[key] = (feats, filled)
            if self.autosave:
                self._save(key)
            else:
                self._dirty.add(key)
        return feats[d.cue, d.base_idx]

    def _table(self, key):
        if key not in self._tables:
            path = self._path(key)
            if path is not None and path.exists():
                with np.load(path) as z:
                    self._tables[key] = (z["feats"], z["filled"])
            else:
                self._tables[key] = (None, None)
        return self._tables[key]

    @staticmethod
    def _grow(feats, filled, n_cue, n_idx, dim):
        if feats is None:
            return np.zeros((n_cue, n_idx, dim), np.float32), np.zeros((n_cue, n_idx), bool)
        if feats.shape[2] != dim:
            raise ValueError(f"feature dim changed from {feats.shape[2]} to {dim}")
        c, n = max(n_cue, feats.shape[0]), max(n_idx, feats.shape[1])
        if (c, n) == feats.shape[:2]:
            return feats, filled
        new_f, new_m = np.zeros((c, n, dim), np.float32), np.zeros((c, n), bool)
        new_f[: feats.shape[0], : feats.shape[1]] = feats
        new_m[: filled.shape[0], : filled.shape[1]] = filled
        return new_f, new_m

    def _path(self, key) -> Path | None:
        if self.root is None:
            return None
        name, family, source = key
        return self.root / name / f"{family}_{source}.npz"

    def _save(self, key) -> None:
        path = self._path(key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        feats, filled = self._tables[key]
        tmp = path.with_suffix(f".tmp{os.getpid()}.npz")
        np.savez(tmp, feats=feats, filled=filled)
        os.replace(tmp, path)
