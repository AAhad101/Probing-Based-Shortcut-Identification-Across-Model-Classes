"""Explaining zoo models and meta-classifiers (Grad-CAM-style analyses, all post-hoc, dev seeds).

    heads.py        fitted heads (lr, mlp, mtl) as frozen torch modules, for gradients
    attribution.py  idea 1: which probes / class outputs a head uses (gradient x input, permutation)
    saliency.py     idea 2: which learned-probe pixels decide the mapping, for one zoo model
    cue_matrix.py   idea 3: each model's cue -> class matrix from the tier-2 cue_only probes
"""

from shortcut_probe.explain.attribution import (gradient_x_input, group_permutation_importance, predicted_column,
                                                summarise_attribution, type_shares)
from shortcut_probe.explain.cue_matrix import cue_class_matrix, cue_follow, mapping_scores, matrix_mapping
from shortcut_probe.explain.heads import DIFFERENTIABLE_HEADS, TorchHead, fit_head, mapping_classes, to_torch
from shortcut_probe.explain.saliency import probe_saliency, saliency_summary, to_float

__all__ = ["DIFFERENTIABLE_HEADS", "TorchHead", "cue_class_matrix", "cue_follow", "fit_head", "gradient_x_input",
           "group_permutation_importance", "mapping_classes", "mapping_scores", "matrix_mapping", "predicted_column",
           "probe_saliency", "saliency_summary", "summarise_attribution", "to_float", "to_torch", "type_shares"]
