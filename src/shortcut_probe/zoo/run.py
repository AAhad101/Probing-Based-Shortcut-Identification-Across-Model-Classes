"""Train and evaluate one ModelSpec; write <out_root>/<spec.id>/{model/, metrics.json}.

metrics.json is written last and doubles as the completion marker: a spec whose
metrics.json exists is skipped (unless overwrite=True), so interrupted runs resume.
"""

import datetime
import json
import os
import platform
import time
from pathlib import Path

from shortcut_probe.data.build import TEST_SPLITS, DatasetBuilder
from shortcut_probe.eval import cue_only_metrics, evaluate
from shortcut_probe.targets import FeatureStore, make_target
from shortcut_probe.zoo.spec import ModelSpec

METRICS_FILE = "metrics.json"
MODEL_DIR = "model"

# Per-dataset hyperparameter changes, applied under each spec's own overrides (which win). CIFAR:
# the pilot (cifar-n6q2g) had LSB mlp / cnn hit the 15-epoch cap in 23/33 and 10/33 runs, so the
# user raised the cap to 30 for CIFAR (2026-11-16). resnet_linear already uses 30. MNIST unchanged.
DATASET_OVERRIDES = {"cifar": {"cnn": {"max_epochs": 30}, "mlp": {"max_epochs": 30}}}


def target_overrides(spec: ModelSpec, dataset: str) -> dict:
    """Hyperparameter overrides for this spec: dataset defaults, then the spec's own overrides."""
    return {**DATASET_OVERRIDES.get(dataset, {}).get(spec.kind, {}), **(spec.overrides or {})}


def is_done(spec: ModelSpec, out_root: str | Path) -> bool:
    return (Path(out_root) / spec.id / METRICS_FILE).exists()


def load_record(spec: ModelSpec, out_root: str | Path) -> dict:
    return json.loads((Path(out_root) / spec.id / METRICS_FILE).read_text())


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def run_one(spec: ModelSpec, out_root: str | Path, builder: DatasetBuilder | None = None,
            feature_store: FeatureStore | None = None, device=None, save_model: bool = True,
            overwrite: bool = False) -> dict:
    out = Path(out_root) / spec.id
    if not overwrite and (out / METRICS_FILE).exists():
        return load_record(spec, out_root)
    out.mkdir(parents=True, exist_ok=True)
    builder = builder or DatasetBuilder()
    start = time.perf_counter()

    if spec.cue_only:
        train, val, test = (builder.make_cue_only_split(spec.family, spec.mapping_id, spec.seed, s)
                            for s in ("train", "val", "test_a"))
    else:
        splits = builder.make_splits(spec.family, spec.mapping_id, spec.rho, spec.seed)
        train, val = splits["train"], splits["val"]
    data_s = time.perf_counter() - start

    target = make_target(spec.kind, spec.family, spec.seed, num_classes=builder.cfg.num_classes,
                         overrides=target_overrides(spec, builder.cfg.dataset), feature_store=feature_store,
                         device=device)
    stats = target.fit(train, val)
    fit_s = time.perf_counter() - start - data_s

    if spec.cue_only:
        metrics = cue_only_metrics(target, test, builder)
    else:
        metrics = evaluate(target, {s: splits[s] for s in TEST_SPLITS})
    eval_s = time.perf_counter() - start - data_s - fit_s

    if save_model:
        target.save(out / MODEL_DIR)
    record = {
        "id": spec.id,
        "spec": spec.to_dict(),
        "dataset": builder.cfg.dataset,
        "hparams": target.hparams,
        "num_params": target.num_params(),
        "train": stats,
        "metrics": metrics,
        "time_s": {"data": data_s, "fit": fit_s, "eval": eval_s, "total": time.perf_counter() - start},
        "device": str(getattr(target, "device", None) or "cpu"),
        "host": platform.node(),
        "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    _write_json(out / METRICS_FILE, record)
    return record
