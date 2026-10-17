"""Meta-classifiers on model descriptors, evaluated with seed-grouped cross-validation.

Two tasks per family:
  mapping   which of the 4 class->cue mappings the model was trained under (chance 25%)
  reliance  acc(TEST-A) - acc(TEST-B), continuous in [0, 0.8]

Heads
  lr   scaler + LogisticRegressionCV (mapping, C tuned) / RidgeCV (reliance, alpha tuned)
  mlp  scaler + MLP (ReLU), no early stopping; weight decay `alpha` and hidden size
       tuned by grid search; the reliance target is standardised while fitting

Cross-validation folds are grouped by zoo seed: a seed's architecture/hyperparameters
are shared by all its models, so test folds only contain architectures the detector has
never seen. Hyperparameters (C, ridge alpha, MLP alpha / hidden size) are tuned by an
inner CV on the training fold only, also grouped by seed (leave-one-seed-out inside the
training fold), so tuning favours settings that transfer to unseen architectures and the
regularisation strength adapts to the zoo size. With a single seed in the training fold
(tiny test setups) the inner CV falls back to (stratified) k-fold, or to fixed defaults.

Features are standardised with a floor on the scale (FlooredStandardScaler) and reliance
predictions are clipped to the training fold's range. Losses: cross-entropy for the mapping
heads (multinomial LR, MLP classifier), squared error for the reliance heads (ridge, MLP
regressor). All metrics are computed on out-of-fold predictions (every model predicted once).
"""

import warnings

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeCV
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

HEADS = ("lr", "mlp")
TASKS = ("mapping", "reliance")
LR_CS = np.logspace(-3, 2, 11)
RIDGE_ALPHAS = np.logspace(-2, 4, 13)
MLP_GRID = {"mlp__alpha": [1e-3, 1e-2, 1e-1, 1.0, 10.0],
            "mlp__hidden_layer_sizes": [(64,), (128,), (256,)]}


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


def inner_splits(x: np.ndarray, y: np.ndarray, groups: np.ndarray, task: str):
    """Splits for hyperparameter tuning inside a training fold (None = too little data to tune)."""
    n_groups = len(np.unique(groups))
    if n_groups >= 2:
        return list(GroupKFold(n_splits=n_groups).split(x, y, groups))
    if task == "mapping":
        n = min(3, int(np.unique(y, return_counts=True)[1].min()))
        return list(StratifiedKFold(n, shuffle=True, random_state=0).split(x, y)) if n >= 2 else None
    n = min(3, len(y))
    return list(KFold(n, shuffle=True, random_state=0).split(x)) if n >= 2 else None


def make_model(task: str, head: str, seed: int = 0, cv=None, n_jobs=None):
    """Untrained detector. `cv` = inner splits for tuning (None -> fixed defaults)."""
    if task not in TASKS or head not in HEADS:
        raise ValueError(f"unknown task/head {task}/{head}")
    if head == "lr":
        if task == "mapping":
            est = (LogisticRegressionCV(Cs=LR_CS, cv=cv, max_iter=3000) if cv is not None
                   else LogisticRegression(max_iter=3000))
        else:
            est = RidgeCV(alphas=RIDGE_ALPHAS, cv=cv)  # cv=None -> efficient leave-one-out
        return make_pipeline(FlooredStandardScaler(), est)
    mlp_cls = MLPClassifier if task == "mapping" else MLPRegressor
    model = Pipeline([("scale", FlooredStandardScaler()),
                      ("mlp", mlp_cls(hidden_layer_sizes=(128,), alpha=0.1, max_iter=2000, random_state=seed))])
    if cv is not None:
        model = GridSearchCV(model, MLP_GRID, cv=cv, n_jobs=n_jobs)
    if task == "reliance":
        model = TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
    return model


def chosen_hparams(model) -> dict:
    """The tuned hyperparameters of a fitted detector (for reporting)."""
    if isinstance(model, TransformedTargetRegressor):
        model = model.regressor_
    if isinstance(model, GridSearchCV):
        return {k.replace("mlp__", ""): (list(v) if isinstance(v, tuple) else v) for k, v in model.best_params_.items()}
    est = model[-1]
    if isinstance(est, LogisticRegressionCV):
        return {"C": float(est.C_[0])}
    if isinstance(est, RidgeCV):
        return {"alpha": float(est.alpha_)}
    return {}


def cross_val_predict_grouped(x: np.ndarray, y: np.ndarray, groups: np.ndarray, task: str, head: str,
                              seed: int = 0, n_jobs=None) -> tuple[np.ndarray, list[dict]]:
    """Out-of-fold predictions with one fold per group value (leave-one-seed-out),
    plus the hyperparameters chosen in each fold."""
    n_splits = len(np.unique(groups))
    if n_splits < 2:
        raise ValueError("need at least two seeds (groups) for grouped cross-validation")
    pred = np.empty(len(y), dtype=y.dtype if task == "mapping" else np.float64)
    chosen = []
    for train, test in GroupKFold(n_splits=n_splits).split(x, y, groups):
        cv = inner_splits(x[train], y[train], groups[train], task)
        model = make_model(task, head, seed, cv=cv, n_jobs=n_jobs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(x[train], y[train])
        p = model.predict(x[test])
        if task == "reliance":  # reliance is bounded: no extrapolation beyond the training range
            p = np.clip(p, y[train].min(), y[train].max())
        pred[test] = p
        chosen.append(chosen_hparams(model))
    return pred, chosen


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
    groups, rho, kind = meta["seed"], meta["rho"], meta["kind"]
    by = {"rho": rho, "kind": kind}
    y_map = meta["mapping_id"].astype(int)
    y_rel = meta["reliance"].astype(float)
    p_map, c_map = cross_val_predict_grouped(x, y_map, groups, "mapping", head, seed, n_jobs)
    p_rel, c_rel = cross_val_predict_grouped(x, y_rel, groups, "reliance", head, seed, n_jobs)
    return {"mapping": mapping_metrics(y_map, p_map, by),
            "reliance": reliance_metrics(y_rel, p_rel, rho, by),
            "chosen_hparams": {"mapping": c_map, "reliance": c_rel},
            "n_models": int(len(x)), "n_features": int(x.shape[1]),
            "predictions": {"mapping": p_map, "reliance": p_rel}}
