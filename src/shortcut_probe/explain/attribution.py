"""Idea 1: which probes (and which class outputs) a meta-classifier uses to decide the mapping.

Two complementary measures, both on the descriptor [N, k*C] (probe-major: probe p, class c is
column p*C + c, as probes.descriptor.featurize builds it):

  gradient_x_input   for each model, the gradient of the head's output (the logit of the mapping
                     it predicts, or the predicted reliance) with respect to the descriptor, times
                     (descriptor - training mean). For the linear head this is exact: the logit
                     splits into these per-feature contributions. Differentiable heads only.
  group_permutation_importance
                     out-of-sample, any head: seed-grouped folds; the head is fitted on the other
                     seeds, then each feature group (e.g. one probe type) is shuffled across the
                     held-out models and the drop in mapping accuracy / within-rho reliance
                     Spearman is recorded.
"""

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from shortcut_probe.detector.meta import mapping_metrics, reliance_metrics
from shortcut_probe.explain.heads import TorchHead, fit_head


def gradient_x_input(torch_head: TorchHead, x: np.ndarray, task: str = "mapping",
                     target_col: np.ndarray | None = None) -> np.ndarray:
    """[N, F] attributions. Mapping: of the logit column `target_col` per row (default: argmax,
    i.e. the predicted mapping). Reliance: of the predicted value."""
    xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
    out = torch_head(xt)
    if task == "mapping":
        cols = out.argmax(1) if target_col is None else torch.as_tensor(target_col, dtype=torch.long)
        out = out.gather(1, cols[:, None]).squeeze(1)
    out.sum().backward()
    return (xt.grad * (xt - torch_head.mean)).detach().numpy().astype(np.float64)


def predicted_column(torch_head: TorchHead, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch_head(torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32)).argmax(1).numpy()


def summarise_attribution(attr: np.ndarray, sizes: dict[str, int], n_classes: int) -> dict[str, np.ndarray]:
    """Mean |attribution| per probe type -> [k_type, C] maps (probe x class output)."""
    absa = np.abs(attr).mean(axis=0)
    out, start = {}, 0
    for name, k in sizes.items():
        out[name] = absa[start: start + k * n_classes].reshape(k, n_classes)
        start += k * n_classes
    if start != attr.shape[1]:
        raise ValueError(f"sizes cover {start} features, attributions have {attr.shape[1]}")
    return out


def type_shares(attr: np.ndarray, sizes: dict[str, int], n_classes: int) -> dict[str, float]:
    """Share of the total |attribution| carried by each probe type (sums to 1)."""
    maps = summarise_attribution(attr, sizes, n_classes)
    total = sum(m.sum() for m in maps.values())
    return {name: float(m.sum() / total) if total > 0 else float("nan") for name, m in maps.items()}


def _scores(meta: dict, p_map: np.ndarray, p_rel: np.ndarray) -> tuple[float, float]:
    acc = mapping_metrics(meta["mapping_id"].astype(int), p_map, {})["acc"]
    within = reliance_metrics(meta["reliance"].astype(float), p_rel, meta["rho"], {})["spearman_within_rho"]
    return acc, within


def group_permutation_importance(x: np.ndarray, meta: dict, feature_groups: dict[str, np.ndarray], head: str,
                                 hparams: dict, n_folds: int = 4, n_repeats: int = 3, seed: int = 0,
                                 rng: np.random.Generator | None = None) -> dict:
    """{"base": {mapping_acc, reliance_within_rho}, "drop": {group: {mapping_acc, reliance_within_rho}}},
    averaged over folds (and repeats of the shuffle). Columns of a group are shuffled together,
    with one permutation of the held-out models, so the group's internal structure is kept."""
    rng = rng or np.random.default_rng(seed)
    groups = meta["seed"]
    y_map, y_rel = meta["mapping_id"].astype(int), meta["reliance"].astype(float)
    n_splits = min(n_folds, len(np.unique(groups)))
    base, drops = [], {g: [] for g in feature_groups}
    for train, test in GroupKFold(n_splits=n_splits).split(x, y_map, groups):
        mt = {k: v[test] for k, v in meta.items()}
        model = _fit(x[train], y_map[train], y_rel[train], head, hparams, seed)
        b = _scores(mt, *model(x[test]))
        base.append(b)
        for g, cols in feature_groups.items():
            for _ in range(n_repeats):
                xp = x[test].copy()
                xp[:, cols] = xp[rng.permutation(len(test))][:, cols]
                s = _scores(mt, *model(xp))
                drops[g].append((b[0] - s[0], b[1] - s[1]))
    base = np.nanmean(np.asarray(base), axis=0)
    return {"base": {"mapping_acc": float(base[0]), "reliance_within_rho": float(base[1])},
            "drop": {g: dict(zip(("mapping_acc", "reliance_within_rho"), np.nanmean(np.asarray(d), axis=0).tolist()))
                     for g, d in drops.items()}}


def _fit(x, y_map, y_rel, head, hparams, seed):
    """A predict function (x -> (mapping, reliance clipped to the training range)) of the head fitted on (x, y)."""
    models = fit_head(head, hparams, x, y_map, y_rel, seed)
    lo, hi = float(y_rel.min()), float(y_rel.max())
    if models["mapping"] is models["reliance"]:  # joint head
        def predict(z):
            m, r = models["mapping"].predict(z)
            return m, np.clip(r, lo, hi)
        return predict
    return lambda z: (models["mapping"].predict(z), np.clip(models["reliance"].predict(z), lo, hi))
