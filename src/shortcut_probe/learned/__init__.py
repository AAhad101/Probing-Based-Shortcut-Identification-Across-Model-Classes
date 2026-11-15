"""Learned probes: probe images optimised jointly with a meta-classifier, through the frozen targets.

    generator.py     probe sources: deep linear generator (ProbeGen-style) and direct pixels
    diff_targets.py  differentiable forward passes of the frozen zoo targets
    train.py         joint training loop (probes + multi-task head)
    evaluate.py      learned vs fixed probe sets with the same heads on the same models
"""

from shortcut_probe.learned.diff_targets import DiffTarget, to_diff
from shortcut_probe.learned.evaluate import compare_probe_sets, random_mix
from shortcut_probe.learned.generator import VARIANTS, DirectProbes, LinearGenerator, make_source, quantise, to_uint8
from shortcut_probe.learned.train import LearnConfig, learn_probes, load_models, select_runs

__all__ = ["VARIANTS", "DiffTarget", "DirectProbes", "LearnConfig", "LinearGenerator", "compare_probe_sets",
           "learn_probes", "load_models", "make_source", "quantise", "random_mix", "select_runs", "to_diff",
           "to_uint8"]
