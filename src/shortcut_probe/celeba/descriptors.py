"""Gather finished CelebA zoo models into detector inputs, in the format of probes.descriptor:

  logp[type]  float32 [N_models, k, 2]   log-probabilities on each fixed probe type
  meta        dict of [N_models] arrays: id, kind, backbone, head, mapping_id, attribute_index,
              direction, rho, seed and the test metrics (reliance, acc_a, acc_b, worst_group, ...)

so shortcut_probe.detector (meta.evaluate_detector, final.tune_heads / score_setting) runs unchanged.
"""

import json
from pathlib import Path

import numpy as np

META_METRICS = ("reliance", "acc_a", "acc_b", "worst_group", "acc_match", "acc_mismatch", "cue_follow", "acc_test",
                "mean_confidence", "mean_entropy")


def collect(roots, probe_kinds: list[str], log=print) -> tuple[dict, dict]:
    runs = sorted(p.parent for root in roots for p in Path(root).glob("*/metrics.json"))
    if not runs:
        raise SystemExit(f"no finished models under {[str(r) for r in roots]}")
    logp = {k: [] for k in probe_kinds}
    keys = ("id", "kind", "backbone", "head", "mapping_id", "attribute_index", "direction", "rho", "seed")
    meta: dict[str, list] = {k: [] for k in (*keys, *META_METRICS)}
    extra: set[str] = set()
    records = []
    for run in runs:
        rec = json.loads((run / "metrics.json").read_text())
        with np.load(run / "probes.npz") as z:
            missing = [k for k in probe_kinds if k not in z.files]
            if missing:
                raise SystemExit(f"{run}: no outputs for probe types {missing} (probes changed after training?)")
            for k in probe_kinds:
                logp[k].append(z[k])
        records.append(rec)
        extra |= {k for k in rec["metrics"] if k.startswith("reliance_any_")}
    for rec in records:
        s = rec["spec"]
        for k in keys:
            meta[k].append(rec["id"] if k == "id" else s[k])
        for m in META_METRICS:
            meta[m].append(rec["metrics"].get(m, np.nan))
    out_meta = {k: np.asarray(v) for k, v in meta.items()}
    for k in sorted(extra):
        out_meta[k] = np.asarray([r["metrics"].get(k, np.nan) for r in records], dtype=np.float64)
    log(f"descriptors: {len(runs)} models, kinds {sorted(set(out_meta['kind'].tolist()))}")
    return {k: np.stack(v).astype(np.float32) for k, v in logp.items()}, out_meta


def save(path: str | Path, logp: dict, meta: dict, info: dict) -> None:
    from shortcut_probe.probes.descriptor import save_descriptors
    save_descriptors(path, logp, meta, info)


def load(path: str | Path):
    from shortcut_probe.probes.descriptor import load_descriptors
    return load_descriptors(path)
