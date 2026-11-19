"""Classifier heads on frozen backbone features (the bulk of the CelebA zoo).

  lr   standardise + L2 logistic regression                       C ~ logU[1e-3, 10]
  svm  standardise + RBF SVM, Platt scaling fitted on the val set  C ~ logU[0.3, 30], gamma = g/dim, g ~ logU[0.3, 3]
  mlp  standardise + 1-hidden-layer MLP (torch, CPU), early stop on val accuracy
                                                                   hidden in {256, 512, 1024}, wd ~ logU[1e-5, 1e-2]

Hyperparameters depend only on (head, seed) (RNG key 71, sub-key HEAD_IDS[head]), so one seed is one
"architecture" across all mappings and rho values, as in the MNIST zoo.

Every head gives log_proba(x) -> [N, 2] (finite) and state() -> dict of arrays (saved as model.npz).
The SVM state stores support-vector ROW INDICES into the feature file instead of the vectors
themselves (a few kB instead of up to 50 MB); reload with from_state(state, features).
"""

import numpy as np
import torch
from scipy.special import log_expit
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from torch import nn

from shortcut_probe.utils.seeding import derive_rng

HEADS = ("lr", "svm", "mlp")
HEAD_IDS = {"lr": 0, "svm": 1, "mlp": 2}


def sample_hparams(head: str, seed: int) -> dict:
    rng = derive_rng(seed, 71, HEAD_IDS[head])
    if head == "lr":
        return {"C": float(10 ** rng.uniform(-3, 1))}
    if head == "svm":
        return {"C": float(10 ** rng.uniform(np.log10(0.3), np.log10(30))),
                "gamma_scale": float(10 ** rng.uniform(np.log10(0.3), np.log10(3)))}
    if head == "mlp":
        return {"hidden": int(rng.choice([256, 512, 1024])), "weight_decay": float(10 ** rng.uniform(-5, -2)),
                "lr": 1e-3, "batch": 256, "max_epochs": 60, "patience": 8}
    raise ValueError(f"unknown head {head!r}; expected one of {HEADS}")


def _two_class_logp(logit1: np.ndarray) -> np.ndarray:
    """[N] logit of class 1 -> [N, 2] log-probabilities (numerically stable, always finite)."""
    logit1 = np.asarray(logit1, dtype=np.float64)
    return np.stack([log_expit(-logit1), log_expit(logit1)], axis=1)


class _Scaler:
    def fit(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.mean, self.scale = x.mean(0), np.maximum(x.std(0), 1e-6)
        return self

    def __call__(self, x):
        return (np.asarray(x, dtype=np.float64) - self.mean) / self.scale


class LRHead:
    def __init__(self, C: float = 1.0, seed: int = 0):
        self.C, self.seed = C, seed

    def fit(self, x, y, x_val=None, y_val=None) -> "LRHead":
        self.scaler = _Scaler().fit(x)
        clf = LogisticRegression(C=self.C, max_iter=3000).fit(self.scaler(x), y)
        self.coef, self.intercept = clf.coef_[0].astype(np.float64), float(clf.intercept_[0])
        return self

    def log_proba(self, x) -> np.ndarray:
        return _two_class_logp(self.scaler(x) @ self.coef + self.intercept)

    def state(self) -> dict:
        return {"mean": self.scaler.mean, "scale": self.scaler.scale, "coef": self.coef,
                "intercept": np.array(self.intercept)}

    @classmethod
    def from_state(cls, s: dict, features=None) -> "LRHead":
        h = cls()
        h.scaler = _Scaler()
        h.scaler.mean, h.scaler.scale = s["mean"], s["scale"]
        h.coef, h.intercept = s["coef"], float(s["intercept"])
        return h


class SVMHead:
    def __init__(self, C: float = 1.0, gamma_scale: float = 1.0, seed: int = 0):
        self.C, self.gamma_scale, self.seed = C, gamma_scale, seed

    def fit(self, x, y, x_val=None, y_val=None, rows=None) -> "SVMHead":
        """`rows` = feature-file row of each training sample (stored instead of the support vectors)."""
        self.scaler = _Scaler().fit(x)
        xs = self.scaler(x)
        self.gamma = self.gamma_scale / xs.shape[1]
        clf = SVC(C=self.C, kernel="rbf", gamma=self.gamma, cache_size=1000).fit(xs, y)
        self.sv = xs[clf.support_]
        self.sv_rows = (np.arange(len(x)) if rows is None else np.asarray(rows))[clf.support_]
        self.dual, self.b = clf.dual_coef_[0].astype(np.float64), float(clf.intercept_[0])
        # Platt scaling on held-out data (val), falling back to the training data
        xp, yp = (x_val, y_val) if x_val is not None and len(np.unique(y_val)) == 2 else (x, y)
        f = self.decision(xp).reshape(-1, 1)
        platt = LogisticRegression(C=1e4, max_iter=1000).fit(f, yp)
        self.pa, self.pb = float(platt.coef_[0, 0]), float(platt.intercept_[0])
        return self

    def decision(self, x) -> np.ndarray:
        """sklearn's decision_function: sum_i dual_i K(sv_i, x) + b (positive -> class 1)."""
        xs = self.scaler(x)
        out = np.empty(len(xs))
        for i in range(0, len(xs), 2048):
            chunk = xs[i: i + 2048]
            d2 = (chunk ** 2).sum(1)[:, None] + (self.sv ** 2).sum(1)[None, :] - 2 * chunk @ self.sv.T
            out[i: i + 2048] = np.exp(-self.gamma * np.maximum(d2, 0)) @ self.dual + self.b
        return out

    def log_proba(self, x) -> np.ndarray:
        return _two_class_logp(self.pa * self.decision(x) + self.pb)

    def state(self) -> dict:
        return {"mean": self.scaler.mean, "scale": self.scaler.scale, "sv_rows": self.sv_rows, "dual": self.dual,
                "b": np.array(self.b), "gamma": np.array(self.gamma), "platt": np.array([self.pa, self.pb])}

    @classmethod
    def from_state(cls, s: dict, features) -> "SVMHead":
        """`features` = the backbone's feature array (rows indexed by sv_rows)."""
        h = cls()
        h.scaler = _Scaler()
        h.scaler.mean, h.scaler.scale = s["mean"], s["scale"]
        h.sv = h.scaler(np.asarray(features[np.sort(s["sv_rows"])], dtype=np.float64))
        order = np.argsort(np.argsort(s["sv_rows"]))  # features were read in sorted order
        h.sv = h.sv[order]
        h.sv_rows, h.dual, h.b = s["sv_rows"], s["dual"], float(s["b"])
        h.gamma = float(s["gamma"])
        h.pa, h.pb = (float(v) for v in s["platt"])
        return h


class _MLP(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def forward(self, x):
        return self.net(x)


class MLPHead:
    def __init__(self, hidden: int = 512, weight_decay: float = 1e-4, lr: float = 1e-3, batch: int = 256,
                 max_epochs: int = 60, patience: int = 8, seed: int = 0):
        self.hidden, self.weight_decay, self.lr, self.batch = hidden, weight_decay, lr, batch
        self.max_epochs, self.patience, self.seed = max_epochs, patience, seed

    def fit(self, x, y, x_val=None, y_val=None) -> "MLPHead":
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            self._fit(x, y, x_val, y_val)
        finally:
            torch.set_num_threads(threads)
        return self

    def _fit(self, x, y, x_val, y_val):
        self.scaler = _Scaler().fit(x)
        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        xt = torch.as_tensor(self.scaler(x), dtype=torch.float32)
        yt = torch.as_tensor(np.asarray(y), dtype=torch.long)
        has_val = x_val is not None and len(x_val)
        xv = torch.as_tensor(self.scaler(x_val), dtype=torch.float32) if has_val else None
        self.net = _MLP(xt.shape[1], self.hidden)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.CrossEntropyLoss()
        best, best_state, bad = -1.0, None, 0
        self.epochs = 0
        for _ in range(self.max_epochs):
            self.net.train()
            perm = torch.randperm(len(xt), generator=gen)
            for i in range(0, len(perm), self.batch):
                idx = perm[i: i + self.batch]
                loss = loss_fn(self.net(xt[idx]), yt[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            self.epochs += 1
            if not has_val:
                continue
            self.net.eval()
            with torch.no_grad():
                acc = float((self.net(xv).argmax(1).numpy() == np.asarray(y_val)).mean())
            if acc > best:
                best, bad = acc, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.best_val_acc = best

    def log_proba(self, x) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            logits = self.net(torch.as_tensor(self.scaler(x), dtype=torch.float32)).double()
            return torch.log_softmax(logits, 1).numpy()

    def state(self) -> dict:
        # weight matrices in fp16 (2,880 MLP heads would be ~7.6 GB in fp32); probe log-probs are
        # computed before saving, so descriptors are exact; a reloaded head differs by ~1e-3
        s = {f"net.{k}": v.numpy().astype(np.float16 if v.ndim == 2 else np.float32)
             for k, v in self.net.state_dict().items()}
        s.update({"mean": self.scaler.mean, "scale": self.scaler.scale, "hidden": np.array(self.hidden)})
        return s

    @classmethod
    def from_state(cls, s: dict, features=None) -> "MLPHead":
        h = cls(hidden=int(s["hidden"]))
        h.scaler = _Scaler()
        h.scaler.mean, h.scaler.scale = s["mean"], s["scale"]
        h.net = _MLP(len(s["mean"]), h.hidden)
        h.net.load_state_dict({k[4:]: torch.as_tensor(np.asarray(v, np.float32)) for k, v in s.items()
                             if k.startswith("net.")})
        return h


HEAD_CLASSES = {"lr": LRHead, "svm": SVMHead, "mlp": MLPHead}


def make_head(head: str, seed: int):
    """Untrained head with the seed's hyperparameters."""
    return HEAD_CLASSES[head](**sample_hparams(head, seed), seed=seed)


def load_head(head: str, state: dict, features=None):
    return HEAD_CLASSES[head].from_state(state, features)
