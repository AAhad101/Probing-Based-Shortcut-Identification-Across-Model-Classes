"""Random forest classifier for the mapping task.

Bootstrap forest of unpruned trees, each split chosen by Gini impurity; predictions average
the trees' class probabilities. No scaling (trees are invariant to it). Regularised by
averaging, random feature subsets (`max_features`) and the minimum leaf size
(`min_samples_leaf`), both tuned by grid search on the inner splits (scored by accuracy).
The grid is fitted on a few seed-grouped folds rather than once per seed, to bound the cost.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

TASK = "mapping"
INNER_FOLDS = 4
N_TREES = 300
GRID = {"max_features": ["sqrt", 0.1, 0.3], "min_samples_leaf": [1, 5, 20]}


def build(seed: int = 0, cv=None, n_jobs=None):
    """Untrained model; `cv` = inner splits for tuning (None -> sqrt features, leaf size 1)."""
    model = RandomForestClassifier(n_estimators=N_TREES, criterion="gini", random_state=seed)
    return GridSearchCV(model, GRID, cv=cv, n_jobs=n_jobs) if cv is not None else model


def chosen_hparams(model) -> dict:
    return dict(model.best_params_) if isinstance(model, GridSearchCV) else {}


def build_fixed(hparams: dict, seed: int = 0):
    """Untrained model with fixed hyperparameters (as returned by chosen_hparams)."""
    return RandomForestClassifier(n_estimators=N_TREES, criterion="gini", random_state=seed, **hparams)
