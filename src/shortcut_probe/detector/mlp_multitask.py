"""Multi-task MLP: one network predicts both the mapping and the reliance.

    descriptor -> scaler -> shared hidden layer (ReLU) -> mapping output (C logits, softmax)
                                                      -> reliance output (1 unit, linear)

    loss = cross-entropy(mapping) + lam * squared error(standardised reliance)

Both outputs train the shared layer, so features useful for one task are available to the
other (e.g. how strongly a model reacts to cue-like inputs informs both its mapping and its
reliance). Reliance is standardised while fitting so the two losses are on similar scales.
Adam with an L2 penalty (`weight_decay`), mini-batches of 200, stopped when the training loss
improves by < tol for `n_iter_no_change` epochs (as sklearn's MLPs do; no validation split).

Hidden size, weight decay and lam are tuned by grid search on the inner splits, scored by
the mean of mapping accuracy and reliance Spearman. Torch on CPU, one thread per fit.
"""

import itertools
import warnings

import numpy as np
import torch
from joblib import Parallel, delayed
from torch import nn

from shortcut_probe.detector.common import FlooredStandardScaler, spearman_score

TASK = "both"
INNER_FOLDS = 4
GRID = {"hidden": [64, 128, 256], "weight_decay": [1e-3, 1e-2, 1e-1], "lam": [0.3, 1.0, 3.0]}
MAX_EPOCHS = 300


class _Net(nn.Module):
    def __init__(self, n_in: int, hidden: int, n_classes: int):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU())
        self.mapping = nn.Linear(hidden, n_classes)
        self.reliance = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.mapping(h), self.reliance(h).squeeze(1)


class MultiTaskMLP:
    """fit(x, y_map, y_rel) -> self; predict(x) -> (mapping labels, reliance values)."""

    def __init__(self, hidden: int = 128, weight_decay: float = 1e-2, lam: float = 1.0, lr: float = 1e-3,
                 batch_size: int = 200, max_epochs: int | None = None, tol: float = 1e-4,
                 n_iter_no_change: int = 10, seed: int = 0):
        self.hidden, self.weight_decay, self.lam, self.lr = hidden, weight_decay, lam, lr
        self.batch_size, self.max_epochs, self.tol = batch_size, max_epochs, tol
        self.n_iter_no_change, self.seed = n_iter_no_change, seed

    def get_params(self) -> dict:
        return {"hidden": self.hidden, "weight_decay": self.weight_decay, "lam": self.lam}

    def fit(self, x: np.ndarray, y_map: np.ndarray, y_rel: np.ndarray) -> "MultiTaskMLP":
        threads = torch.get_num_threads()
        torch.set_num_threads(1)  # tiny network: one thread is fastest and safe under joblib
        try:
            self._fit(x, y_map, y_rel)
        finally:
            torch.set_num_threads(threads)
        return self

    def _fit(self, x, y_map, y_rel) -> None:
        self.scaler_ = FlooredStandardScaler().fit(x)
        self.classes_ = np.unique(y_map)
        self.rel_mean_ = float(np.mean(y_rel))
        self.rel_std_ = float(max(np.std(y_rel), 1e-8))
        xt = torch.as_tensor(self.scaler_.transform(x), dtype=torch.float32)
        mt = torch.as_tensor(np.searchsorted(self.classes_, y_map), dtype=torch.long)
        rt = torch.as_tensor((np.asarray(y_rel, dtype=np.float64) - self.rel_mean_) / self.rel_std_,
                             dtype=torch.float32)

        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        self.net_ = _Net(xt.shape[1], self.hidden, len(self.classes_))
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        ce, mse = nn.CrossEntropyLoss(), nn.MSELoss()
        best, bad = np.inf, 0
        self.n_epochs_ = 0
        for _ in range(self.max_epochs or MAX_EPOCHS):
            self.net_.train()
            perm = torch.randperm(len(xt), generator=gen)
            total = 0.0
            for i in range(0, len(perm), self.batch_size):
                idx = perm[i: i + self.batch_size]
                logits, rel = self.net_(xt[idx])
                loss = ce(logits, mt[idx]) + self.lam * mse(rel, rt[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            self.n_epochs_ += 1
            epoch_loss = total / len(xt)
            if epoch_loss > best - self.tol:
                bad += 1
                if bad >= self.n_iter_no_change:
                    break
            else:
                bad = 0
            best = min(best, epoch_loss)

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.net_.eval()
        logits, rel = self.net_(torch.as_tensor(self.scaler_.transform(x), dtype=torch.float32))
        return self.classes_[logits.argmax(1).numpy()], rel.numpy().astype(np.float64) * self.rel_std_ + self.rel_mean_


def _fit_score(params: dict, seed: int, x, y_map, y_rel, train, test) -> float:
    model = MultiTaskMLP(**params, seed=seed).fit(x[train], y_map[train], y_rel[train])
    p_map, p_rel = model.predict(x[test])
    return 0.5 * (float((p_map == y_map[test]).mean()) + spearman_score(y_rel[test], p_rel))


class TunedMultiTaskMLP:
    """Grid search over GRID on the given inner splits, then a refit on all the data."""

    def __init__(self, seed: int = 0, cv=None, n_jobs=None):
        self.seed, self.cv, self.n_jobs = seed, cv, n_jobs

    def fit(self, x: np.ndarray, y_map: np.ndarray, y_rel: np.ndarray) -> "TunedMultiTaskMLP":
        combos = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
        if self.cv is None:
            self.best_params_ = MultiTaskMLP().get_params()
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = Parallel(n_jobs=self.n_jobs)(
                    delayed(_fit_score)(c, self.seed, x, y_map, y_rel, tr, te) for c in combos for tr, te in self.cv)
            mean = np.asarray(scores).reshape(len(combos), len(self.cv)).mean(axis=1)
            self.best_params_ = combos[int(np.argmax(mean))]
        self.model_ = MultiTaskMLP(**self.best_params_, seed=self.seed).fit(x, y_map, y_rel)
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.model_.predict(x)


def build(seed: int = 0, cv=None, n_jobs=None) -> TunedMultiTaskMLP:
    return TunedMultiTaskMLP(seed, cv, n_jobs)


def chosen_hparams(model: TunedMultiTaskMLP) -> dict:
    return dict(model.best_params_)


def build_fixed(hparams: dict, seed: int = 0) -> MultiTaskMLP:
    """Untrained model with fixed hyperparameters (as returned by chosen_hparams); the input
    layer takes whatever feature count it is fitted on."""
    return MultiTaskMLP(**hparams, seed=seed)
