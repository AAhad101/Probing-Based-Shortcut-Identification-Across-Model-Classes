"""Descriptors: each frozen target's log-probabilities on fixed probe sets.

extract_descriptors(run_dirs, probe_sets) loads every saved model once, feeds all probe
sets through predict_log_proba, and returns
  logp[kind]  float32 [N_models, k, C]   one array per probe kind (fixed probe order)
  meta        dict of [N_models] arrays: id, family, kind, mapping_id, rho, seed and the
              model's metrics (reliance, acc_a, acc_b, acc_c, cue_follow_c, ...)

featurize(logp, variant) turns [N, k, C] into a flat feature matrix:
  logp      log-probabilities as they are                           [N, k*C]
  centred   minus each probe's mean over classes (= centred logits)   [N, k*C]
  entropy   per-probe predictive entropy only (the control)          [N, k]
Class order is the model's output order (class 0..C-1); it is never sorted, because the
mapping is defined in terms of which class each cue drives.
"""

import json
import time
from pathlib import Path

import numpy as np

from shortcut_probe.targets import load_target

VARIANTS = ("logp", "centred", "entropy")
META_METRICS = ("reliance", "acc_a", "acc_b", "acc_c", "cue_follow_c", "cue_gap_b")


def find_runs(root: str | Path) -> list[Path]:
    """Model run directories (with metrics.json and a saved model) under `root`."""
    return sorted(p.parent for p in Path(root).glob("*/metrics.json") if (p.parent / "model").is_dir())


def extract_descriptors(run_dirs: list[Path], probe_sets: dict[str, np.ndarray], device=None,
                        verbose: bool = True) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    kinds = list(probe_sets)
    sizes = [len(probe_sets[k]) for k in kinds]
    all_probes = np.concatenate([probe_sets[k] for k in kinds])
    out = {k: [] for k in kinds}
    meta: dict[str, list] = {key: [] for key in ("id", "family", "kind", "tag", "mapping_id", "rho", "seed")}
    meta.update({m: [] for m in META_METRICS})
    start = time.perf_counter()
    for i, run in enumerate(run_dirs):
        rec = json.loads((run / "metrics.json").read_text())
        target = load_target(run / "model", device=device)
        logp = target.predict_log_proba(all_probes)
        for k, chunk in zip(kinds, np.split(logp, np.cumsum(sizes)[:-1])):
            out[k].append(chunk)
        s = rec["spec"]
        meta["id"].append(rec["id"])
        for key in ("family", "kind", "mapping_id", "rho", "seed"):
            meta[key].append(s[key])
        meta["tag"].append(s.get("tag", ""))
        for m in META_METRICS:
            meta[m].append(rec["metrics"].get(m, np.nan))
        if verbose and ((i + 1) % 50 == 0 or i + 1 == len(run_dirs)):
            print(f"  descriptors: {i + 1}/{len(run_dirs)} models ({time.perf_counter() - start:.0f}s)", flush=True)
    logp = {k: np.stack(v).astype(np.float32) for k, v in out.items()}
    return logp, {k: np.asarray(v) for k, v in meta.items()}


def save_descriptors(path: str | Path, logp: dict, meta: dict, probe_info: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"logp__{k}": v for k, v in logp.items()}
    arrays.update({f"meta__{k}": v for k, v in meta.items()})
    np.savez_compressed(path, probe_info=json.dumps(probe_info), **arrays)


def load_descriptors(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    with np.load(path, allow_pickle=False) as z:
        logp = {k[len("logp__"):]: z[k] for k in z.files if k.startswith("logp__")}
        meta = {k[len("meta__"):]: z[k] for k in z.files if k.startswith("meta__")}
        info = json.loads(str(z["probe_info"]))
    return logp, meta, info


def featurize(logp: np.ndarray, variant: str) -> np.ndarray:
    """[N, k, C] log-probabilities -> [N, features] for one descriptor variant."""
    if variant == "logp":
        x = logp
    elif variant == "centred":
        x = logp - logp.mean(axis=2, keepdims=True)
    elif variant == "entropy":
        x = -(np.exp(logp) * logp).sum(axis=2)
    else:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    return x.reshape(len(x), -1).astype(np.float64)
