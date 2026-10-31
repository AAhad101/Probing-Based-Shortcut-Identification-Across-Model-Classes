"""Random forest regressor for the reliance task.

Bootstrap forest of unpruned trees, each split chosen by squared error (variance
reduction); predictions average the trees' leaf means. Same tuning as the classifier
(`max_features`, `min_samples_leaf` on a few seed-grouped folds), scored by Spearman.
"""

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

from shortcut_probe.detector import rf_classifier
from shortcut_probe.detector.common import SPEARMAN_SCORER

TASK = "reliance"
INNER_FOLDS = rf_classifier.INNER_FOLDS
GRID = rf_classifier.GRID


def build(seed: int = 0, cv=None, n_jobs=None):
    """Untrained model; `cv` = inner splits for tuning (None -> sqrt features, leaf size 1)."""
    model = RandomForestRegressor(n_estimators=rf_classifier.N_TREES, criterion="squared_error",
                                  max_features="sqrt", random_state=seed)
    return GridSearchCV(model, GRID, cv=cv, n_jobs=n_jobs, scoring=SPEARMAN_SCORER) if cv is not None else model


chosen_hparams = rf_classifier.chosen_hparams


def build_fixed(hparams: dict, seed: int = 0):
    """Untrained model with fixed hyperparameters (as returned by chosen_hparams)."""
    return RandomForestRegressor(n_estimators=rf_classifier.N_TREES, criterion="squared_error",
                                 random_state=seed, **hparams)
