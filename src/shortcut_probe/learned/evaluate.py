"""Compare probe sets (learned vs fixed) with the same heads on the same models.

Every probe set is a uint8 array [k, 28, 28, 3]. All models -- including the classical ones,
which took no part in learning the probes -- are probed through the normal uint8 interface,
and each head is fitted with fixed hyperparameters on the training-seed descriptors and
scored on the evaluation-seed descriptors (detector.final.score_setting). So the only thing
that differs between rows of the same head is the probe images.
"""

from pathlib import Path

import numpy as np

from shortcut_probe.data.build import DatasetBuilder
from shortcut_probe.detector.final import score_setting
from shortcut_probe.probes.descriptor import extract_descriptors, featurize
from shortcut_probe.probes.generate import kinds_for, make_probes


def random_mix(family: str, k: int, builder: DatasetBuilder, seed: int = 0) -> np.ndarray:
    """k fixed tier-0 probes: equal shares of every tier-0 type (the first types get the remainder)."""
    kinds = kinds_for(family, (0,))
    sizes = [k // len(kinds) + (i < k % len(kinds)) for i in range(len(kinds))]
    return np.concatenate([make_probes(kind, family, n, builder, seed) for kind, n in zip(kinds, sizes) if n])


def compare_probe_sets(train_runs: list[Path], eval_runs: list[Path], probe_sets: dict[str, np.ndarray],
                       hparams: dict, heads, variants=("logp", "entropy"), device=None, seed: int = 0,
                       verbose: bool = True) -> tuple[list[dict], dict]:
    """rows [{probes, variant, head, result}], and the evaluation models' meta arrays.
    hparams: {head: {"mapping": {...}, "reliance": {...}}} (results/final/chosen_hparams.json, one family)."""
    logp_tr, meta_tr = extract_descriptors(train_runs, probe_sets, device=device, verbose=verbose)
    logp_ev, meta_ev = extract_descriptors(eval_runs, probe_sets, device=device, verbose=verbose)
    rows = []
    for name in probe_sets:
        for variant in variants:
            x_tr, x_ev = featurize(logp_tr[name], variant), featurize(logp_ev[name], variant)
            for head in heads:
                res = score_setting(x_tr, meta_tr, x_ev, meta_ev, head, hparams[head], seed)
                rows.append({"probes": name, "variant": variant, "head": head, "result": res})
    return rows, meta_ev
