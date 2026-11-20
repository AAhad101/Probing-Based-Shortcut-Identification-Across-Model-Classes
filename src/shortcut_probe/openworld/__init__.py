"""Open-world shortcut identification (post-hoc, 2026-11-20): instead of choosing one of the 4 fixed
class->cue mappings, say for EACH class which cue it relies on, and (inversion) synthesise that cue.

    readout.py    per-class cue readout: from the cue->class matrix (zero training) and a
                  class-equivariant per-class head on fixed-probe descriptors (leave-one-mapping-out)
    inversion.py  trigger inversion through a frozen zoo model with the learned probe generator as the
                  image prior; the synthesised cue is compared with the real one
"""

from shortcut_probe.openworld.readout import (assign_cues, class_rows, column_argmax, mapping_from_cues,
                                              per_class_scores)

__all__ = ["assign_cues", "class_rows", "column_argmax", "mapping_from_cues", "per_class_scores"]
