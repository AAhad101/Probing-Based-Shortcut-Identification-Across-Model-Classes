"""Logistic regression for the mapping task (linear head).

scaler + multinomial logistic regression (cross-entropy + L2 penalty). The inverse penalty
strength C is tuned by LogisticRegressionCV on the inner splits (scored by accuracy).
"""

import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.pipeline import make_pipeline

from shortcut_probe.detector.common import FlooredStandardScaler

TASK = "mapping"
INNER_FOLDS = None  # leave-one-seed-out: cheap enough
CS = np.logspace(-3, 2, 11)


def build(seed: int = 0, cv=None, n_jobs=None):
    """Untrained model; `cv` = inner splits for tuning (None -> fixed default C = 1)."""
    est = (LogisticRegressionCV(Cs=CS, cv=cv, max_iter=3000, n_jobs=n_jobs) if cv is not None
           else LogisticRegression(max_iter=3000))
    return make_pipeline(FlooredStandardScaler(), est)


def chosen_hparams(model) -> dict:
    est = model[-1]
    return {"C": float(est.C_[0])} if isinstance(est, LogisticRegressionCV) else {}


def build_fixed(hparams: dict, seed: int = 0):
    """Untrained model with fixed hyperparameters (as returned by chosen_hparams)."""
    return make_pipeline(FlooredStandardScaler(), LogisticRegression(C=hparams["C"], max_iter=3000))
