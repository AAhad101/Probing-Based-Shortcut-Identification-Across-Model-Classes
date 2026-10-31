"""Meta-classifiers that predict a model's shortcut mapping and reliance from its descriptor.

One module per model: logistic, ridge, mlp_classifier, mlp_regressor, mlp_multitask,
rf_classifier, rf_regressor. meta.py pairs them into heads and runs the cross-validation.
"""

from shortcut_probe.detector.common import TASKS, FlooredStandardScaler, inner_splits
from shortcut_probe.detector.meta import (HEADS, JOINT, SEPARATE, cross_val_predict_grouped,
                                          cross_val_predict_joint, evaluate_detector, fit_predict_fixed,
                                          make_model, mapping_metrics, reliance_metrics, tune)

__all__ = ["HEADS", "JOINT", "SEPARATE", "TASKS", "FlooredStandardScaler", "cross_val_predict_grouped",
           "cross_val_predict_joint", "evaluate_detector", "fit_predict_fixed", "inner_splits", "make_model",
           "mapping_metrics", "reliance_metrics", "tune"]
