"""MLP classifier for the mapping task.

scaler + one hidden ReLU layer + softmax output (cross-entropy + L2 weight decay `alpha`),
Adam, no early stopping. Hidden size and alpha are tuned by grid search on the inner
splits (scored by accuracy). The grid is fitted on a few seed-grouped folds rather than once
per seed: leave-one-seed-out made this head ~7,200 fits per setting (~35 min).
"""

from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from shortcut_probe.detector.common import FlooredStandardScaler

TASK = "mapping"
INNER_FOLDS = 4
GRID = {"mlp__alpha": [1e-3, 1e-2, 1e-1, 1.0, 10.0],
        "mlp__hidden_layer_sizes": [(64,), (128,), (256,)]}


def build(seed: int = 0, cv=None, n_jobs=None):
    """Untrained model; `cv` = inner splits for tuning (None -> hidden 128, alpha 0.1)."""
    model = build_fixed({"hidden_layer_sizes": [128], "alpha": 0.1}, seed)
    return GridSearchCV(model, GRID, cv=cv, n_jobs=n_jobs) if cv is not None else model


def build_fixed(hparams: dict, seed: int = 0):
    """Untrained model with fixed hyperparameters (as returned by chosen_hparams); the input
    layer takes whatever feature count it is fitted on."""
    return Pipeline([("scale", FlooredStandardScaler()),
                     ("mlp", MLPClassifier(hidden_layer_sizes=tuple(hparams["hidden_layer_sizes"]),
                                           alpha=hparams["alpha"], max_iter=2000, random_state=seed))])


def chosen_hparams(model) -> dict:
    if not isinstance(model, GridSearchCV):
        return {}  # fixed defaults
    return {k.replace("mlp__", ""): (list(v) if isinstance(v, tuple) else v) for k, v in model.best_params_.items()}
