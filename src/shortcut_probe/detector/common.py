"""Pieces shared by every meta-classifier: feature scaling and inner (tuning) splits."""

import numpy as np
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import make_scorer
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

TASKS = ("mapping", "reliance")


class FlooredStandardScaler(TransformerMixin, BaseEstimator):
    """(x - mean) / max(std, min_scale). A plain StandardScaler divides near-constant
    features (e.g. the entropy of a very confident model, ~1e-30) by their tiny std, so any
    test value explodes; the floor keeps such features near-constant instead."""

    def __init__(self, min_scale: float = 1e-3):
        self.min_scale = min_scale

    def fit(self, x, y=None):
        x = np.asarray(x, dtype=np.float64)
        self.mean_ = x.mean(axis=0)
        self.scale_ = np.maximum(x.std(axis=0), self.min_scale)
        return self

    def transform(self, x):
        return (np.asarray(x, dtype=np.float64) - self.mean_) / self.scale_


def spearman_score(y: np.ndarray, pred: np.ndarray) -> float:
    """Rank correlation of predictions with the truth: the reliance tuning score, matching
    the headline reliance metric. Constant predictions (no ranking at all) score 0."""
    if len(y) < 3 or np.std(y) == 0 or np.std(pred) == 0:
        return 0.0
    return float(spearmanr(y, pred).statistic)


SPEARMAN_SCORER = make_scorer(spearman_score)


def inner_splits(x: np.ndarray, y: np.ndarray, groups: np.ndarray, task: str, max_splits: int | None = None):
    """Splits for hyperparameter tuning inside a training fold (None = too little data to tune).

    Grouped by seed: leave-one-seed-out, or `max_splits` seed-grouped folds for heads whose
    grid is too expensive to fit once per seed. With a single seed (tiny test setups) it
    falls back to (stratified) k-fold."""
    n_groups = len(np.unique(groups))
    if n_groups >= 2:
        n = n_groups if max_splits is None else min(n_groups, max_splits)
        return list(GroupKFold(n_splits=n).split(x, y, groups))
    if task == "mapping":
        n = min(3, int(np.unique(y, return_counts=True)[1].min()))
        return list(StratifiedKFold(n, shuffle=True, random_state=0).split(x, y)) if n >= 2 else None
    n = min(3, len(y))
    return list(KFold(n, shuffle=True, random_state=0).split(x)) if n >= 2 else None
