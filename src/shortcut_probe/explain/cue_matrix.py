"""Idea 3: each model's shortcut as a cue -> class matrix.

The tier-2 `cue_only` probes carry one cue and no digit; probe i carries cue i % num_cues
(probes.generate._cue_only). Averaging a model's predicted class probabilities over the probes
of each cue gives M [num_cues, C]: row = cue shown, column = class predicted.

A model that follows the shortcut of mapping m (class y <- cue mappings[m, y]) puts its mass
on the cells (mappings[m, y], y). From M alone, with no training:
  matrix_mapping   the mapping whose cells hold the most mass (a zero-training mapping detector)
  cue_follow       mean mass on the true mapping's cells (1/C = ignores the cue, 1 = obeys it)
Uses tier-2 knowledge (the real cues): an upper-bound picture, not a tier-0 detector.
"""

import numpy as np


def cue_class_matrix(proba: np.ndarray, cues: np.ndarray, num_cues: int) -> np.ndarray:
    """Mean predicted probabilities [num_cues, C] over the probes of each cue."""
    proba, cues = np.asarray(proba, dtype=np.float64), np.asarray(cues)
    missing = sorted(set(range(num_cues)) - set(cues.tolist()))
    if missing:
        raise ValueError(f"no probe carries cue(s) {missing}")
    return np.stack([proba[cues == c].mean(axis=0) for c in range(num_cues)])


def mapping_scores(matrix: np.ndarray, mappings: np.ndarray) -> np.ndarray:
    """[n_mappings]: mean mass on each mapping's (cue, class) cells."""
    classes = np.arange(mappings.shape[1])
    return np.asarray([matrix[m, classes].mean() for m in mappings])


def matrix_mapping(matrix: np.ndarray, mappings: np.ndarray) -> int:
    """Index of the mapping that best explains the matrix."""
    return int(np.argmax(mapping_scores(matrix, mappings)))


def cue_follow(matrix: np.ndarray, mapping: np.ndarray) -> float:
    """Mean probability that a cue-only image is put in the class the mapping pairs with that cue."""
    return float(matrix[mapping, np.arange(len(mapping))].mean())
