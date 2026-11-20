"""Post-hoc analyses of the CelebA detector that need no meta-classifier training.

  probe_labels   target + candidate-attribute labels of every face probe (from the probe pool rows)
  direct_audit   the "just measure it" baseline: with labelled probes, score every candidate mapping
                 (attribute, direction) by how much better the model does on probes where the
                 attribute agrees with the class than where it disagrees, and read off the mapping
                 (largest gap) and a reliance estimate. Needs tier-2 knowledge (target labels).
  confusion      mapping confusion matrix
  spillover      mean reliance on every candidate attribute, by planted attribute

direct_audit uses the probability of the true class instead of 0/1 correctness ("soft accuracy"),
so a handful of probes per group still gives a continuous, tie-free score. For mapping m with
attribute a and direction d, per class c: match_c = mean p_true over probes of class c whose a is
the value m pairs with c, mismatch_c = the other value; gap_m = mean_c match_c - mean_c mismatch_c.
Since reliance = (rho - 1/2) * (acc_match - acc_mismatch) on the test set (splits.shortcut_metrics),
the estimate with a known rho is (rho - 1/2) * max_m gap_m; without rho it is max_m gap_m (same
ranking within a rho).
"""

import numpy as np

from shortcut_probe.celeba.attrs import AttrTable
from shortcut_probe.celeba.config import CelebAConfig
from shortcut_probe.celeba.probes import probe_rows
from shortcut_probe.celeba.splits import mappings

FACE_TYPES = ("faces", "faces_noisy", "faces_attr", "faces_conflict")


def probe_labels(table: AttrTable, cfg: CelebAConfig, kinds=FACE_TYPES) -> dict[str, dict[str, np.ndarray]]:
    """{probe type: {target: [k], attribute: [k], ...}} for face probe types (rows as in make_probes)."""
    out = {}
    for kind in kinds:
        rows = probe_rows(table, cfg, kind, cfg.probe_k)
        if rows is None:
            raise ValueError(f"{kind} is not a face probe type")
        out[kind] = {name: table.column(name)[rows].astype(np.int64) for name in (cfg.target, *cfg.attributes)}
    return out


def mapping_gaps(logp: np.ndarray, y: np.ndarray, attrs: dict[str, np.ndarray], cfg: CelebAConfig) -> np.ndarray:
    """logp [N_models, k, 2] on labelled probes -> [N_models, num_mappings] soft-accuracy gaps."""
    p_true = np.exp(np.take_along_axis(logp, y[None, :, None], axis=2)[..., 0])  # [N, k]
    gaps = np.zeros((len(logp), cfg.num_mappings))
    for m in mappings(cfg):
        a = attrs[m.attribute]
        per = {}
        for kind_of in ("match", "mismatch"):
            accs = []
            for c in (0, 1):
                mv = int(m.mapped_value(c))
                sel = (y == c) & ((a == mv) if kind_of == "match" else (a != mv))
                accs.append(p_true[:, sel].mean(1) if sel.any() else np.full(len(logp), np.nan))
            per[kind_of] = np.nanmean(np.stack(accs), axis=0)
        g = per["match"] - per["mismatch"]
        gaps[:, m.mapping_id] = np.nan_to_num(g, nan=0.0)
    return gaps


def direct_audit(logp_by_kind: dict, labels: dict, kinds, cfg: CelebAConfig, rho=None) -> dict:
    """Pool the labelled probe types `kinds`; returns mapping prediction, reliance estimate(s), gaps."""
    logp = np.concatenate([logp_by_kind[k] for k in kinds], axis=1)
    y = np.concatenate([labels[k][cfg.target] for k in kinds])
    attrs = {a: np.concatenate([labels[k][a] for k in kinds]) for a in cfg.attributes}
    gaps = mapping_gaps(logp, y, attrs, cfg)
    best = gaps.max(1)
    out = {"mapping": gaps.argmax(1), "reliance_gap": best, "gaps": gaps}
    if rho is not None:
        out["reliance_rho"] = (np.asarray(rho, dtype=float) - 0.5) * best
    return out


def confusion(true: np.ndarray, pred: np.ndarray, n: int) -> np.ndarray:
    """[n, n] counts, rows = true mapping, columns = predicted."""
    m = np.zeros((n, n), dtype=np.int64)
    np.add.at(m, (np.asarray(true, int), np.asarray(pred, int)), 1)
    return m


def spillover(meta: dict, attributes) -> np.ndarray:
    """[len(attributes), len(attributes)]: mean reliance_any_<column attr> over models whose planted
    attribute is the row attr (needs the reliance_any_* columns from descriptors.collect)."""
    planted = np.asarray(meta["attribute_index"]).astype(int)
    out = np.full((len(attributes), len(attributes)), np.nan)
    for i in range(len(attributes)):
        sel = planted == i
        for j, a in enumerate(attributes):
            col = f"reliance_any_{a}"
            if col in meta and sel.any():
                out[i, j] = float(np.nanmean(np.asarray(meta[col], dtype=float)[sel]))
    return out
