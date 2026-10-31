"""Meta-classifier registry and seed-grouped cross-validation.

Two tasks per family:
  mapping   which of the 4 class->cue mappings the model was trained under (chance 25%)
  reliance  acc(TEST-A) - acc(TEST-B), continuous in [0, 0.8]

Heads (one module per model, see each file for the loss and tuning grid)
  lr   logistic.py (mapping)        + ridge.py (reliance)
  mlp  mlp_classifier.py (mapping)  + mlp_regressor.py (reliance)
  rf   rf_classifier.py (mapping)   + rf_regressor.py (reliance)
  mtl  mlp_multitask.py: one network for both tasks

Cross-validation folds are grouped by zoo seed: a seed's architecture/hyperparameters
are shared by all its models, so test folds only contain architectures the detector has
never seen. Hyperparameters are tuned by an inner CV on the training fold only, also grouped
by seed (leave-one-seed-out for the linear head, 4 seed-grouped folds for mlp, rf and mtl), so tuning
favours settings that transfer to unseen architectures. With a single seed in the training
fold (tiny test setups) the inner CV falls back to (stratified) k-fold, or to fixed defaults.

Reliance predictions are clipped to the training fold's range. All metrics are computed on
out-of-fold predictions (every model predicted once).

Final evaluation (scripts/final_eval.py): `tune` picks one setting per head on all dev seeds
(leave-one-seed-out), `fit_predict_fixed` refits it on the dev seeds and predicts the test seeds.
"""

import warnings
from types import ModuleType

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GroupKFold

from shortcut_probe.detector import (logistic, mlp_classifier, mlp_multitask, mlp_regressor, rf_classifier,
                                     rf_regressor, ridge)
from shortcut_probe.detector.common import TASKS, inner_splits

SEPARATE = {"lr": {"mapping": logistic, "reliance": ridge},
            "mlp": {"mapping": mlp_classifier, "reliance": mlp_regressor},
            "rf": {"mapping": rf_classifier, "reliance": rf_regressor}}
JOINT = {"mtl": mlp_multitask}
HEADS = (*SEPARATE, *JOINT)


def head_module(task: str, head: str) -> ModuleType:
    if task not in TASKS or head not in SEPARATE:
        raise ValueError(f"unknown task/head {task}/{head} (joint heads {list(JOINT)} predict both tasks)")
    return SEPARATE[head][task]


def make_model(task: str, head: str, seed: int = 0, cv=None, n_jobs=None):
    """Untrained single-task detector. `cv` = inner splits for tuning (None -> fixed defaults)."""
    return head_module(task, head).build(seed, cv=cv, n_jobs=n_jobs)


def _clip(pred: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Reliance is bounded: no extrapolation beyond the training range."""
    return np.clip(pred, y_train.min(), y_train.max())


def cross_val_predict_grouped(x: np.ndarray, y: np.ndarray, groups: np.ndarray, task: str, head: str,
                              seed: int = 0, n_jobs=None) -> tuple[np.ndarray, list[dict]]:
    """Out-of-fold predictions with one fold per group value (leave-one-seed-out),
    plus the hyperparameters chosen in each fold."""
    module = head_module(task, head)
    n_splits = len(np.unique(groups))
    if n_splits < 2:
        raise ValueError("need at least two seeds (groups) for grouped cross-validation")
    pred = np.empty(len(y), dtype=y.dtype if task == "mapping" else np.float64)
    chosen = []
    for train, test in GroupKFold(n_splits=n_splits).split(x, y, groups):
        cv = inner_splits(x[train], y[train], groups[train], task, module.INNER_FOLDS)
        model = module.build(seed, cv=cv, n_jobs=n_jobs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(x[train], y[train])
        p = model.predict(x[test])
        pred[test] = _clip(p, y[train]) if task == "reliance" else p
        chosen.append(module.chosen_hparams(model))
    return pred, chosen


def cross_val_predict_joint(x: np.ndarray, y_map: np.ndarray, y_rel: np.ndarray, groups: np.ndarray, head: str,
                            seed: int = 0, n_jobs=None) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """As cross_val_predict_grouped, for a head that predicts both tasks with one model."""
    module = JOINT[head]
    n_splits = len(np.unique(groups))
    if n_splits < 2:
        raise ValueError("need at least two seeds (groups) for grouped cross-validation")
    p_map = np.empty(len(y_map), dtype=y_map.dtype)
    p_rel = np.empty(len(y_rel), dtype=np.float64)
    chosen = []
    for train, test in GroupKFold(n_splits=n_splits).split(x, y_map, groups):
        cv = inner_splits(x[train], y_map[train], groups[train], "mapping", module.INNER_FOLDS)
        model = module.build(seed, cv=cv, n_jobs=n_jobs).fit(x[train], y_map[train], y_rel[train])
        m, r = model.predict(x[test])
        p_map[test], p_rel[test] = m, _clip(r, y_rel[train])
        chosen.append(module.chosen_hparams(model))
    return p_map, p_rel, chosen


def tune(x: np.ndarray, y_map: np.ndarray, y_rel: np.ndarray, groups: np.ndarray, head: str,
         seed: int = 0, n_jobs=None) -> dict:
    """Hyperparameters of `head` chosen on all of (x, y) by leave-one-seed-out CV over the
    head's grids: {"mapping": {...}, "reliance": {...}} (a joint head: the same dict twice).
    Used for the final evaluation, where one setting is fixed before the test seeds are seen."""
    n_splits = len(np.unique(groups))
    if n_splits < 2:
        raise ValueError("need at least two seeds (groups) for leave-one-seed-out tuning")
    splits = list(GroupKFold(n_splits=n_splits).split(x, y_map, groups))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if head in JOINT:
            module = JOINT[head]
            hp = module.chosen_hparams(module.build(seed, cv=splits, n_jobs=n_jobs).fit(x, y_map, y_rel))
            return {"mapping": hp, "reliance": hp}
        out = {}
        for task, y in (("mapping", y_map), ("reliance", y_rel)):
            module = head_module(task, head)
            out[task] = module.chosen_hparams(module.build(seed, cv=splits, n_jobs=n_jobs).fit(x, y))
        return out


def fit_predict_fixed(x_train: np.ndarray, y_map: np.ndarray, y_rel: np.ndarray, x_test: np.ndarray, head: str,
                      hparams: dict, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Fit `head` with fixed hyperparameters (from tune) on the training set and predict the
    test set: (mapping, reliance). Only the input size adapts to x; nothing is re-tuned."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if head in JOINT:
            model = JOINT[head].build_fixed(hparams["mapping"], seed).fit(x_train, y_map, y_rel)
            p_map, p_rel = model.predict(x_test)
        else:
            p_map = head_module("mapping", head).build_fixed(hparams["mapping"], seed).fit(x_train, y_map).predict(x_test)
            p_rel = head_module("reliance", head).build_fixed(hparams["reliance"], seed).fit(x_train, y_rel).predict(x_test)
    return p_map, _clip(np.asarray(p_rel, dtype=np.float64), y_rel)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def mapping_metrics(y: np.ndarray, pred: np.ndarray, by: dict[str, np.ndarray]) -> dict:
    out = {"acc": float((pred == y).mean())}
    for name, values in by.items():
        out[f"acc_by_{name}"] = {str(v): float((pred[values == v] == y[values == v]).mean())
                                 for v in np.unique(values)}
    return out


def reliance_metrics(y: np.ndarray, pred: np.ndarray, rho: np.ndarray, by: dict[str, np.ndarray]) -> dict:
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    within = [_spearman(y[rho == r], pred[rho == r]) for r in np.unique(rho)]
    out = {
        "spearman": _spearman(y, pred),
        "pearson": float(pearsonr(y, pred).statistic) if np.std(pred) > 0 else float("nan"),
        "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "mae": float(np.abs(y - pred).mean()),
        "spearman_within_rho": float(np.nanmean(within)) if within else float("nan"),
    }
    for name, values in by.items():
        out[f"spearman_by_{name}"] = {str(v): _spearman(y[values == v], pred[values == v])
                                      for v in np.unique(values)}
    return out


def evaluate_detector(x: np.ndarray, meta: dict[str, np.ndarray], head: str, seed: int = 0, n_jobs=None) -> dict:
    """Both tasks for one feature matrix; meta needs mapping_id, reliance, rho, seed, kind."""
    if head not in HEADS:
        raise ValueError(f"unknown head {head!r}; expected one of {HEADS}")
    groups, rho, kind = meta["seed"], meta["rho"], meta["kind"]
    by = {"rho": rho, "kind": kind}
    y_map = meta["mapping_id"].astype(int)
    y_rel = meta["reliance"].astype(float)
    if head in JOINT:
        p_map, p_rel, c = cross_val_predict_joint(x, y_map, y_rel, groups, head, seed, n_jobs)
        c_map = c_rel = c
    else:
        p_map, c_map = cross_val_predict_grouped(x, y_map, groups, "mapping", head, seed, n_jobs)
        p_rel, c_rel = cross_val_predict_grouped(x, y_rel, groups, "reliance", head, seed, n_jobs)
    return {"mapping": mapping_metrics(y_map, p_map, by),
            "reliance": reliance_metrics(y_rel, p_rel, rho, by),
            "chosen_hparams": {"mapping": c_map, "reliance": c_rel},
            "n_models": int(len(x)), "n_features": int(x.shape[1]),
            "predictions": {"mapping": p_map, "reliance": p_rel}}
