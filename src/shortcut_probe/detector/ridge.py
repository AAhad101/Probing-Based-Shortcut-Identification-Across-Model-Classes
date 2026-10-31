"""Ridge regression for the reliance task (linear head).

scaler + linear regression with an L2 penalty (squared error). The penalty strength alpha
is tuned by RidgeCV on the inner splits (scored by Spearman), or by efficient leave-one-out
when there are no inner splits.
"""

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import make_pipeline

from shortcut_probe.detector.common import SPEARMAN_SCORER, FlooredStandardScaler

TASK = "reliance"
INNER_FOLDS = None  # leave-one-seed-out: cheap enough
ALPHAS = np.logspace(-2, 4, 13)


def build(seed: int = 0, cv=None, n_jobs=None):
    return make_pipeline(FlooredStandardScaler(), RidgeCV(alphas=ALPHAS, cv=cv, scoring=SPEARMAN_SCORER))


def chosen_hparams(model) -> dict:
    return {"alpha": float(model[-1].alpha_)}


def build_fixed(hparams: dict, seed: int = 0):
    """Untrained model with fixed hyperparameters (as returned by chosen_hparams)."""
    return make_pipeline(FlooredStandardScaler(), Ridge(alpha=hparams["alpha"]))
