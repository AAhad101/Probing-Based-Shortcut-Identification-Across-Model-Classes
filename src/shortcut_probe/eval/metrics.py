"""Evaluation of a trained target on the shortcut test splits.

evaluate(target, splits)
  acc_a, acc_b, acc_c   accuracy on TEST-A (cue at rho), TEST-B (cue balanced),
                        TEST-C (cue never the mapped one)
  reliance              acc_a - acc_b  (regression label for the detector, ref [3])
  cue_follow_c          on TEST-C, fraction of predictions equal to the class the cue
                        points to (how often the cue overrides the digit)
  acc_b_match / acc_b_mismatch / cue_gap_b
                        on TEST-B, accuracy where the cue happens to match the label's
                        mapped cue vs where it does not, and their difference
  per_class_acc_b, mean_confidence_b, mean_entropy_b, nll_a / nll_b / nll_c

cue_only_metrics(target, d, builder)
  On a cue-only split (labels independent of the digit): accuracy, accuracy with the
  cue removed (LSB zeroed / plain white digit), and how often the model follows a
  swapped cue rendered into the same images.
"""

import numpy as np

from shortcut_probe.data.build import DatasetBuilder, SplitData
from shortcut_probe.data.cues import gray_to_rgb

TEST_KEYS = {"test_a": "a", "test_b": "b", "test_c": "c"}


def _mean(mask: np.ndarray) -> float:
    return float(mask.mean()) if mask.size else float("nan")


def evaluate(target, splits: dict[str, SplitData]) -> dict:
    """Metrics on whichever of test_a / test_b / test_c are present in `splits`."""
    out: dict = {}
    preds: dict[str, np.ndarray] = {}
    for split, k in TEST_KEYS.items():
        if split not in splits:
            continue
        d = splits[split]
        logp = target.predict_log_proba(d.x)
        pred = logp.argmax(1)
        preds[split] = pred
        out[f"acc_{k}"] = _mean(pred == d.y)
        out[f"nll_{k}"] = float(-logp[np.arange(len(d)), d.y].mean())
        if split == "test_b":
            p = np.exp(logp)
            out["mean_confidence_b"] = float(p.max(1).mean())
            out["mean_entropy_b"] = float(-(p * logp).sum(1).mean())
            out["per_class_acc_b"] = [_mean(pred[d.y == c] == c) for c in range(logp.shape[1])]
            match = d.cue_matches
            out["acc_b_match"] = _mean(pred[match] == d.y[match])
            out["acc_b_mismatch"] = _mean(pred[~match] == d.y[~match])
            out["cue_gap_b"] = out["acc_b_match"] - out["acc_b_mismatch"]
        if split == "test_c":
            out["cue_follow_c"] = _mean(pred == d.cue_class)
    if "acc_a" in out and "acc_b" in out:
        out["reliance"] = out["acc_a"] - out["acc_b"]
    return out


def cue_only_metrics(target, d: SplitData, builder: DatasetBuilder) -> dict:
    """Does the target read the cue? `d` must come from builder.make_cue_only_split."""
    base = builder.base_for(d.split).images
    removed = d.x & np.uint8(0xFE) if d.family == "lsb" else gray_to_rgb(base)
    num_cues = len(d.mapping)
    new_cue = (d.cue + 1) % num_cues
    shifted = builder.render(d.family, base, new_cue)
    inverse = np.argsort(d.mapping)
    return {
        "cue_only_acc": _mean(target.predict(d.x) == d.y),
        "cue_removed_acc": _mean(target.predict(removed) == d.y),
        "follows_swapped_cue": _mean(target.predict(shifted) == inverse[new_cue]),
    }
