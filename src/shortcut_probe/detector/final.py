"""Final evaluation: one setting per head, chosen on the dev seeds, scored once on the test seeds.

1. tune_heads: for each head, its hyperparameters are chosen by leave-one-seed-out CV over all
   dev models, on one tuning feature set (tier 0 probes, logp descriptor).
2. score_setting: for any probe group / variant, the head is refitted with those fixed
   hyperparameters on all dev models (only the input size follows the features) and predicts
   the test models. Metrics as in cross-validation (meta.mapping_metrics / reliance_metrics).
"""

import numpy as np

from shortcut_probe.detector.meta import fit_predict_fixed, mapping_metrics, reliance_metrics, tune


def _targets(meta: dict) -> tuple[np.ndarray, np.ndarray]:
    return meta["mapping_id"].astype(int), meta["reliance"].astype(float)


def tune_heads(x_dev: np.ndarray, meta_dev: dict, heads, seed: int = 0, n_jobs=None, log=print) -> dict:
    """{head: {"mapping": hparams, "reliance": hparams}} tuned on the dev models."""
    y_map, y_rel = _targets(meta_dev)
    out = {}
    for head in heads:
        out[head] = tune(x_dev, y_map, y_rel, meta_dev["seed"], head, seed, n_jobs)
        log(f"  tuned {head:3}: mapping {out[head]['mapping']}  reliance {out[head]['reliance']}")
    return out


def score_setting(x_dev: np.ndarray, meta_dev: dict, x_test: np.ndarray, meta_test: dict, head: str,
                  hparams: dict, seed: int = 0) -> dict:
    """Fit on all dev models with fixed `hparams`, score on the test models."""
    y_map, y_rel = _targets(meta_dev)
    t_map, t_rel = _targets(meta_test)
    p_map, p_rel = fit_predict_fixed(x_dev, y_map, y_rel, x_test, head, hparams, seed)
    by = {"rho": meta_test["rho"], "kind": meta_test["kind"]}
    return {"mapping": mapping_metrics(t_map, p_map, by),
            "reliance": reliance_metrics(t_rel, p_rel, meta_test["rho"], by),
            "n_train": int(len(x_dev)), "n_test": int(len(x_test)), "n_features": int(x_dev.shape[1]),
            "predictions": {"mapping": p_map, "reliance": p_rel}}
