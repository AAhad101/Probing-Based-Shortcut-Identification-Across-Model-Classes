"""Target models for the zoo: small CNN, MLP, ResNet-18 linear probe, LR, RBF SVM.

    from shortcut_probe.targets import make_target, load_target
    t = make_target("cnn", "lsb", seed=0)        # hyperparameters sampled from the seed
    stats = t.fit(train, val)                     # SplitData from DatasetBuilder
    p = t.predict_proba(x_uint8)                  # [N, num_classes]
    t.save(path); t2 = load_target(path)
"""

from shortcut_probe.targets.features import FeatureStore
from shortcut_probe.targets.interface import Target, load_target
from shortcut_probe.targets.registry import TARGETS, make_target, sample_hparams

__all__ = ["FeatureStore", "Target", "TARGETS", "load_target", "make_target", "sample_hparams"]
