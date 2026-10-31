"""MLP regressor for the reliance task.

scaler + one hidden ReLU layer + one linear output (squared error + L2 weight decay
`alpha`), Adam, no early stopping. The reliance target is standardised while fitting.
Hidden size and alpha are tuned by grid search on a few seed-grouped inner folds (as the
classifier), scored by Spearman.
"""

from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from shortcut_probe.detector import mlp_classifier
from shortcut_probe.detector.common import SPEARMAN_SCORER, FlooredStandardScaler

TASK = "reliance"
INNER_FOLDS = mlp_classifier.INNER_FOLDS
GRID = mlp_classifier.GRID


def build(seed: int = 0, cv=None, n_jobs=None):
    """Untrained model; `cv` = inner splits for tuning (None -> hidden 128, alpha 0.1)."""
    model = _mlp({"hidden_layer_sizes": [128], "alpha": 0.1}, seed)
    if cv is not None:
        model = GridSearchCV(model, GRID, cv=cv, n_jobs=n_jobs, scoring=SPEARMAN_SCORER)
    return TransformedTargetRegressor(regressor=model, transformer=StandardScaler())


def build_fixed(hparams: dict, seed: int = 0):
    """Untrained model with fixed hyperparameters (as returned by chosen_hparams)."""
    return TransformedTargetRegressor(regressor=_mlp(hparams, seed), transformer=StandardScaler())


def _mlp(hparams: dict, seed: int) -> Pipeline:
    return Pipeline([("scale", FlooredStandardScaler()),
                     ("mlp", MLPRegressor(hidden_layer_sizes=tuple(hparams["hidden_layer_sizes"]),
                                          alpha=hparams["alpha"], max_iter=2000, random_state=seed))])


def chosen_hparams(model) -> dict:
    return mlp_classifier.chosen_hparams(model.regressor_)
