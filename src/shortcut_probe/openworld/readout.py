"""Per-class cue readout: for every class, which of the candidate cues drives it.

Output is a cue id per class (a [C] vector per model) instead of one of the 4 mapping ids, so any
of the 5! = 120 class->cue assignments can be named, not only the 4 the zoo was trained under.

Sources of per-class scores S [cues, C] (higher = class more likely driven by that cue):
  - the cue->class matrix of explain.cue_matrix (tier-2 cue_only probes, no training)
  - a class-equivariant head (scripts/openworld_readout.py): one classifier shared by all classes,
    fed only class c's column of the descriptor (logp[:, :, c] on the fixed probes) and asked for
    class c's cue. It never sees which class a row is, so under leave-one-mapping-out it must
    name (class, cue) pairs it never saw: with the 4 mutually deranged mappings every (class, cue)
    pair belongs to exactly one mapping.

Decoding: column_argmax (each class independently) or assign_cues (Hungarian: one cue per class,
i.e. a permutation; only valid when there are as many cues as classes and they are used once).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def column_argmax(scores: np.ndarray) -> np.ndarray:
    """scores [..., cues, C] -> [..., C] best cue per class, independently."""
    return np.asarray(scores).argmax(axis=-2)


def assign_cues(scores: np.ndarray) -> np.ndarray:
    """scores [cues, C] (or [N, cues, C]) -> cue per class, one cue used at most once (max total score)."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim == 3:
        return np.stack([assign_cues(s) for s in scores])
    cue_idx, cls_idx = linear_sum_assignment(-scores)
    out = np.full(scores.shape[1], -1)
    out[cls_idx] = cue_idx
    return out


def mapping_from_cues(scores: np.ndarray, mappings: np.ndarray) -> np.ndarray:
    """Closed-world decoding of per-class scores: [N, cues, C] -> best of the known mappings [N]."""
    scores = np.asarray(scores)
    classes = np.arange(mappings.shape[1])
    totals = np.stack([scores[:, m, classes].sum(-1) for m in mappings], axis=1)
    return totals.argmax(1)


def per_class_scores(pred: np.ndarray, true: np.ndarray) -> dict:
    """pred, true: [N, C] cue ids -> per-class accuracy, all-classes-right rate, per-class-position acc."""
    pred, true = np.asarray(pred), np.asarray(true)
    hit = pred == true
    return {"class_acc": float(hit.mean()), "all_right": float(hit.all(1).mean()),
            "by_class": [float(v) for v in hit.mean(0)]}


def class_rows(logp: dict[str, np.ndarray], kinds, variant: str = "logp") -> np.ndarray:
    """Class-equivariant features: [N, k, C] per probe type -> [N, C, F], row (i, c) = class c's column only.

    variant 'logp' uses log p(c | probe); 'centred' subtracts each probe's mean over classes first.
    The class index itself is never a feature."""
    cols = []
    for kind in kinds:
        x = np.asarray(logp[kind], dtype=np.float64)
        if variant == "centred":
            x = x - x.mean(axis=2, keepdims=True)
        elif variant != "logp":
            raise ValueError(f"unknown variant {variant!r} (logp, centred)")
        cols.append(np.transpose(x, (0, 2, 1)))  # [N, C, k]
    return np.concatenate(cols, axis=2)

