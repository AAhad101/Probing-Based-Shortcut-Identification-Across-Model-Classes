"""Classical targets: hand-crafted features -> logistic regression or RBF SVM.

Feature sets
  hog_colour  HOG on the per-pixel channel max + joint RGB histogram of stroke
              pixels. Default for the colour family. Blind to LSB (each value moves
              by at most 1), so for LSB it is only used as a negative control.
  raw         the 2352 raw pixel values in [0, 1]. Default for the LSB family.

Both models standardise features first. The SVM is a Nystroem RBF approximation
followed by a linear SVM; it has no native probabilities, so its decision scores
are turned into softmax probabilities with a single temperature fitted on the
validation set (temperature scaling).
"""

from pathlib import Path

import joblib
import numpy as np
from scipy.special import log_softmax, softmax

from shortcut_probe.data.build import SplitData
from shortcut_probe.targets.interface import Target, check_images
from shortcut_probe.targets.torch_base import choice, log_uniform

MODEL_FILE = "model.joblib"
FEATURE_SETS = ("hog_colour", "raw")
STROKE_THRESHOLD = 32  # channel-max value above which a pixel counts as stroke for the histogram


def raw_features(x: np.ndarray) -> np.ndarray:
    check_images(x)
    return x.reshape(len(x), -1).astype(np.float32) / 255.0


def colour_histogram(x: np.ndarray, bins: int) -> np.ndarray:
    """Normalised joint RGB histogram (bins^3) over stroke pixels of each image."""
    n = len(x)
    q = (x.astype(np.int64) * bins) // 256
    code = (q[..., 0] * bins + q[..., 1]) * bins + q[..., 2]  # [N, 28, 28]
    stroke = x.max(axis=-1) > STROKE_THRESHOLD
    offsets = np.arange(n)[:, None, None] * bins ** 3
    hist = np.bincount((code + offsets)[stroke], minlength=n * bins ** 3).reshape(n, bins ** 3)
    return (hist / np.maximum(stroke.sum(axis=(1, 2)), 1)[:, None]).astype(np.float32)


def hog_colour_features(x: np.ndarray, pixels_per_cell: int, orientations: int, hist_bins: int) -> np.ndarray:
    from skimage.feature import hog

    check_images(x)
    gray = x.max(axis=-1)
    hogs = np.stack([hog(g, orientations=orientations, pixels_per_cell=(pixels_per_cell, pixels_per_cell),
                         cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True) for g in gray])
    return np.concatenate([hogs.astype(np.float32), colour_histogram(x, hist_bins)], axis=1)


class ClassicalTarget(Target):
    """Base for LR / SVM on a fixed feature set."""

    def __init__(self, family, num_classes, hparams, seed, feature_store=None, device=None):
        super().__init__(family, num_classes, hparams, seed, feature_store, device)
        if self.hparams["features"] not in FEATURE_SETS:
            raise ValueError(f"unknown feature set {self.hparams['features']!r}")
        self.model = None

    @staticmethod
    def _sample_features(family: str, rng: np.random.Generator) -> dict:
        if family == "lsb":
            return {"features": "raw"}
        return {"features": "hog_colour", "pixels_per_cell": choice(rng, [4, 7]),
                "orientations": choice(rng, [9, 12]), "hist_bins": choice(rng, [4, 8])}

    def feature_name(self) -> str:
        h = self.hparams
        return f"hog_ppc{h['pixels_per_cell']}_o{h['orientations']}_b{h['hist_bins']}"

    def extract(self, x: np.ndarray) -> np.ndarray:
        h = self.hparams
        if h["features"] == "raw":
            return raw_features(x)
        return hog_colour_features(x, h["pixels_per_cell"], h["orientations"], h["hist_bins"])

    def features(self, d: SplitData) -> np.ndarray:
        if self.hparams["features"] == "hog_colour" and self.feature_store is not None:
            return self.feature_store.get(self.feature_name(), self.extract, d)
        return self.extract(d.x)

    def _save_state(self, path: Path) -> None:
        joblib.dump(self.state(), path / MODEL_FILE, compress=3)

    def _load_state(self, path: Path) -> None:
        self.load_state(joblib.load(path / MODEL_FILE))

    def state(self) -> dict:
        return {"model": self.model}

    def load_state(self, state: dict) -> None:
        self.model = state["model"]


class LRTarget(ClassicalTarget):
    kind = "lr"

    @classmethod
    def sample_hparams(cls, family: str, rng: np.random.Generator) -> dict:
        return {**cls._sample_features(family, rng), "C": log_uniform(rng, 1e-2, 1e1), "max_iter": 300}

    def fit(self, train: SplitData, val: SplitData) -> dict:
        import time

        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        start = time.perf_counter()
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=self.hparams["C"],
                                                                        max_iter=self.hparams["max_iter"]))
        self.model.fit(self.features(train), train.y)
        val_acc = float((self.model.predict(self.features(val)) == val.y).mean())
        return {"best_val_acc": val_acc, "num_params": self.num_params(),
                "train_time_s": time.perf_counter() - start}

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self.extract(x)).astype(np.float32)

    def predict_log_proba(self, x: np.ndarray) -> np.ndarray:
        # log-softmax of the decision function: sklearn's predict_log_proba is log(predict_proba),
        # which underflows to -inf on confident (e.g. out-of-distribution probe) inputs.
        s = self.model.decision_function(self.extract(x))
        if s.ndim == 1:  # binary: P(class 1) = sigmoid(s) = softmax([0, s])
            s = np.stack([np.zeros_like(s), s], axis=1)
        return log_softmax(s, axis=1).astype(np.float32)

    def num_params(self) -> int:
        lr = self.model[-1]
        return int(lr.coef_.size + lr.intercept_.size)


class SVMTarget(ClassicalTarget):
    kind = "svm"

    def __init__(self, family, num_classes, hparams, seed, feature_store=None, device=None):
        super().__init__(family, num_classes, hparams, seed, feature_store, device)
        self.beta = 1.0  # inverse temperature for softmax over decision scores

    @classmethod
    def sample_hparams(cls, family: str, rng: np.random.Generator) -> dict:
        return {**cls._sample_features(family, rng),
                "n_components": choice(rng, [500, 1000]),
                "gamma_scale": log_uniform(rng, 0.3, 3.0),  # gamma = gamma_scale / n_features
                "C": log_uniform(rng, 0.1, 10.0)}

    def fit(self, train: SplitData, val: SplitData) -> dict:
        import time

        from sklearn.kernel_approximation import Nystroem
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import LinearSVC

        start = time.perf_counter()
        f_train = self.features(train)
        h = self.hparams
        n_components = min(h["n_components"], len(f_train))
        self.model = make_pipeline(
            StandardScaler(),
            Nystroem(kernel="rbf", gamma=h["gamma_scale"] / f_train.shape[1], n_components=n_components,
                     random_state=self.seed),
            LinearSVC(C=h["C"], random_state=self.seed),
        )
        self.model.fit(f_train, train.y)
        scores = self._scores_from_features(self.features(val))
        self.beta = fit_inverse_temperature(scores, val.y)
        val_acc = float((scores.argmax(1) == val.y).mean())
        return {"best_val_acc": val_acc, "beta": self.beta, "num_params": self.num_params(),
                "train_time_s": time.perf_counter() - start}

    def _scores_from_features(self, f: np.ndarray) -> np.ndarray:
        s = self.model.decision_function(f)
        if s.ndim == 1:  # binary problem: sklearn returns one score
            s = np.stack([-s, s], axis=1)
        return s

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return softmax(self.beta * self._scores_from_features(self.extract(x)), axis=1).astype(np.float32)

    def predict_log_proba(self, x: np.ndarray) -> np.ndarray:
        return log_softmax(self.beta * self._scores_from_features(self.extract(x)), axis=1).astype(np.float32)

    def num_params(self) -> int:
        svm = self.model[-1]
        return int(svm.coef_.size + svm.intercept_.size)

    def state(self) -> dict:
        return {"model": self.model, "beta": self.beta}

    def load_state(self, state: dict) -> None:
        self.model, self.beta = state["model"], state["beta"]


def fit_inverse_temperature(scores: np.ndarray, y: np.ndarray) -> float:
    """beta minimising validation NLL of softmax(beta * scores), by grid search."""
    betas = np.logspace(-1, 3, 161)
    nll = [-log_softmax(b * scores, axis=1)[np.arange(len(y)), y].mean() for b in betas]
    return float(betas[int(np.argmin(nll))])
