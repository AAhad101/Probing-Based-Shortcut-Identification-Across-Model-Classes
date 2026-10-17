"""Meta-classifiers that predict a model's shortcut mapping and reliance from its descriptor."""

from shortcut_probe.detector.meta import (HEADS, TASKS, cross_val_predict_grouped, evaluate_detector,
                                          inner_splits, make_model)

__all__ = ["HEADS", "TASKS", "cross_val_predict_grouped", "evaluate_detector", "inner_splits", "make_model"]
