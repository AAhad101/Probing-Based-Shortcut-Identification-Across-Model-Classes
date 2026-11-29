"""CelebA zoo specs and runners.

A Spec is (kind, mapping_id, rho, seed). kind = "<backbone>_<head>" (e.g. clip_b32_svm) for the
head zoo, or a fine-tune kind (resnet50_ft). Parts:
  heads     cfg.backbones x cfg.heads x mappings x (rho_grid + extra_rhos) x (dev + test seeds)
  finetune  cfg.ft_kinds x mappings x (rho_grid + extra_rhos) x cfg.ft_seeds
  pilot     cfg.backbones x cfg.heads x mappings x pilot_rhos x pilot_seeds
  ood       cfg.ood_backbones x cfg.heads x mappings x (rho_grid + extra_rhos) x cfg.ood_seeds: backbones
            the detector never trains on (out-of-zoo test), kept in their own root

Each finished model is a directory <root>/<id>/ with
  metrics.json  spec, hyperparameters, training stats and test metrics (splits.shortcut_metrics,
                plus reliance_any_<attribute> for every candidate attribute)
  probes.npz    {probe type: [k, 2] log-probabilities} on the fixed probes
  model.npz     head weights (heads only; fine-tuned weights only if keep_weights_dir is given)
metrics.json is written last, so its presence marks a model as done (runs resume).
"""

import json
import os
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from shortcut_probe.celeba.attrs import AttrTable
from shortcut_probe.celeba.config import CelebAConfig
from shortcut_probe.celeba.features import feature_path, load_features, load_probe_features, probe_feature_path
from shortcut_probe.celeba.finetune import FT_KINDS
from shortcut_probe.celeba.heads import HEADS, load_head, make_head, sample_hparams
from shortcut_probe.celeba.splits import attribute_reliance, get_mapping, pool, sample_indices, shortcut_metrics

PARTS = ("heads", "finetune", "pilot", "ood")


@dataclass(frozen=True)
class Spec:
    kind: str
    mapping_id: int
    rho: float
    seed: int

    @property
    def id(self) -> str:
        return f"{self.kind}_m{self.mapping_id}_r{self.rho:g}_s{self.seed}"

    @property
    def is_finetune(self) -> bool:
        return self.kind in FT_KINDS

    @property
    def backbone(self) -> str:
        return FT_KINDS[self.kind] if self.is_finetune else self.kind.rsplit("_", 1)[0]

    @property
    def head(self) -> str:
        return "ft" if self.is_finetune else self.kind.rsplit("_", 1)[1]


def head_kinds(cfg: CelebAConfig, backbones=None) -> list[str]:
    for h in cfg.heads:
        if h not in HEADS:
            raise ValueError(f"unknown head {h!r}")
    return [f"{b}_{h}" for b in (cfg.backbones if backbones is None else backbones) for h in cfg.heads]


def zoo_specs(cfg: CelebAConfig, part: str, seeds=None) -> list[Spec]:
    if part == "heads":
        kinds, rhos, default_seeds = head_kinds(cfg), cfg.zoo_rhos, cfg.zoo_seeds
    elif part == "finetune":
        kinds, rhos, default_seeds = list(cfg.ft_kinds), cfg.zoo_rhos, cfg.ft_seeds
    elif part == "pilot":
        kinds, rhos, default_seeds = head_kinds(cfg), cfg.pilot_rhos, cfg.pilot_seeds
    elif part == "ood":
        kinds, rhos, default_seeds = head_kinds(cfg, cfg.ood_backbones), cfg.zoo_rhos, cfg.ood_seeds
    else:
        raise ValueError(f"unknown part {part!r}; expected one of {PARTS}")
    seeds = default_seeds if seeds is None else seeds
    return [Spec(k, m, float(r), int(s)) for s in seeds for k in kinds for m in range(cfg.num_mappings) for r in rhos]


def part_root(cfg: CelebAConfig, part: str) -> Path:
    return cfg.out_dir / {"heads": "zoo", "finetune": "zoo_ft", "pilot": "pilot", "ood": "zoo_ood"}[part]


def is_done(spec: Spec, root: Path) -> bool:
    return (Path(root) / spec.id / "metrics.json").exists()


class Context:
    """Data shared by all models in one process: attribute table, test rows/labels, probes and
    (memory-mapped) features, loaded lazily and cached."""

    def __init__(self, cfg: CelebAConfig, table: AttrTable):
        self.cfg, self.table = cfg, table
        self.y_all = table.column(cfg.target).astype(np.int64)
        self.test_rows = pool(table, cfg, "test")
        self.y_test = self.y_all[self.test_rows]
        self.attr_test = {a: table.column(a)[self.test_rows].astype(np.int64) for a in cfg.attributes}
        self._features, self._probe_features, self._probes = {}, {}, None

    def features(self, backbone: str) -> np.ndarray:
        if backbone not in self._features:
            path = feature_path(self.cfg, backbone)
            if not path.exists():
                raise FileNotFoundError(f"{path} missing: run scripts/celeba/extract_features.py first")
            self._features[backbone] = load_features(path)
        return self._features[backbone]

    def probe_features(self, backbone: str) -> dict:
        if backbone not in self._probe_features:
            path = probe_feature_path(self.cfg, backbone)
            if not path.exists():
                raise FileNotFoundError(f"{path} missing: run scripts/celeba/extract_features.py first")
            self._probe_features[backbone] = load_probe_features(path)
        return self._probe_features[backbone]

    def probes(self) -> dict:
        if self._probes is None:
            from shortcut_probe.celeba.probes import load_probes, probes_path
            self._probes = load_probes(probes_path(self.cfg))
        return self._probes

    def rows(self, spec: Spec) -> tuple[np.ndarray, np.ndarray]:
        mapping = get_mapping(self.cfg, spec.mapping_id)
        return (sample_indices(self.table, self.cfg, mapping, spec.rho, spec.seed, "train"),
                sample_indices(self.table, self.cfg, mapping, spec.rho, spec.seed, "val"))

    def test_metrics(self, spec: Spec, logp_test: np.ndarray) -> dict:
        mapping = get_mapping(self.cfg, spec.mapping_id)
        pred = logp_test.argmax(1)
        m = shortcut_metrics(pred, self.y_test, self.attr_test[mapping.attribute], mapping, spec.rho)
        for name, rel in attribute_reliance(pred, self.y_test, self.attr_test, spec.rho).items():
            m[f"reliance_any_{name}"] = rel
        p = np.exp(logp_test)
        m["mean_confidence"] = float(p.max(1).mean())
        m["mean_entropy"] = float(-(p * logp_test).sum(1).mean())
        return m


def _spec_record(cfg: CelebAConfig, spec: Spec) -> dict:
    mapping = get_mapping(cfg, spec.mapping_id)
    return {**asdict(spec), "id": spec.id, "backbone": spec.backbone, "head": spec.head,
            "attribute": mapping.attribute, "attribute_index": mapping.attribute_index,
            "direction": mapping.direction, "target": cfg.target}


def _write(root: Path, spec: Spec, record: dict, probes_logp: dict, model_state: dict | None) -> None:
    out = Path(root) / spec.id
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "probes.npz", **{k: v.astype(np.float32) for k, v in probes_logp.items()})
    if model_state is not None:
        np.savez_compressed(out / "model.npz", **model_state)
    tmp = out / "metrics.json.tmp"
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(out / "metrics.json")
    (out / "error.txt").unlink(missing_ok=True)


def run_head_spec(spec: Spec, ctx: Context, root: Path) -> dict:
    start = time.perf_counter()
    feats = ctx.features(spec.backbone)
    tr, va = ctx.rows(spec)
    x_tr, x_va = np.asarray(feats[np.sort(tr)], np.float32), np.asarray(feats[np.sort(va)], np.float32)
    tr, va = np.sort(tr), np.sort(va)
    y_tr, y_va = ctx.y_all[tr], ctx.y_all[va]
    head = make_head(spec.head, spec.seed)
    if spec.head == "svm":
        head.fit(x_tr, y_tr, x_va, y_va, rows=tr)
    else:
        head.fit(x_tr, y_tr, x_va, y_va)
    logp_test = head.log_proba(np.asarray(feats[ctx.test_rows], np.float32))
    probes_logp = {k: head.log_proba(v) for k, v in ctx.probe_features(spec.backbone).items()}
    record = {"id": spec.id, "spec": _spec_record(ctx.cfg, spec), "hparams": sample_hparams(spec.head, spec.seed),
              "train": {"train_acc": float((head.log_proba(x_tr).argmax(1) == y_tr).mean()),
                        "val_acc": float((head.log_proba(x_va).argmax(1) == y_va).mean()),
                        "n_train": int(len(tr)), "n_val": int(len(va)),
                        "seconds": time.perf_counter() - start},
              "metrics": ctx.test_metrics(spec, logp_test)}
    _write(root, spec, record, probes_logp, head.state())
    return record


def run_ft_spec(spec: Spec, ctx: Context, root: Path, source, device, workers: int = 8,
                keep_weights_dir: str | Path | None = None, pretrained: bool = True, max_epochs=None,
                log=print) -> dict:
    import torch

    from shortcut_probe.celeba.finetune import finetune, predict_logp
    from shortcut_probe.celeba.images import CelebAImages
    start = time.perf_counter()
    tr, va = ctx.rows(spec)
    model, stats = finetune(spec.kind, spec.seed, source, ctx.table.files, tr, ctx.y_all[tr], va, ctx.y_all[va],
                            device, workers, pretrained, max_epochs, log)
    test_loader = torch.utils.data.DataLoader(CelebAImages(source, ctx.table.files, ctx.test_rows), batch_size=256,
                                              num_workers=workers, pin_memory=device.type == "cuda")
    logp_test = predict_logp(model, test_loader, device)
    probes_logp = {k: predict_logp(model, v, device) for k, v in ctx.probes().items()}
    if keep_weights_dir:
        Path(keep_weights_dir).mkdir(parents=True, exist_ok=True)
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                   Path(keep_weights_dir) / f"{spec.id}.pt")
    stats["seconds"] = time.perf_counter() - start
    record = {"id": spec.id, "spec": _spec_record(ctx.cfg, spec), "hparams": stats.pop("hparams"),
              "train": {**stats, "n_train": int(len(tr)), "n_val": int(len(va))},
              "metrics": ctx.test_metrics(spec, logp_test)}
    _write(root, spec, record, probes_logp, None)
    return record


def reload_head(spec: Spec, root: Path, ctx: Context):
    """A saved head model (e.g. to probe it with new probes later)."""
    with np.load(Path(root) / spec.id / "model.npz") as z:
        state = {k: z[k] for k in z.files}
    return load_head(spec.head, state, ctx.features(spec.backbone) if spec.head == "svm" else None)


# ---------------------------------------------------------------- head launcher (CPU, joblib)

_CTX: Context | None = None


def _worker_run(cfg: CelebAConfig, spec: Spec, root: str) -> tuple[str, str | None]:
    global _CTX
    try:
        if _CTX is None or _CTX.cfg != cfg:
            from shortcut_probe.celeba.attrs import load_attr_table
            _CTX = Context(cfg, load_attr_table(cfg.data_dir))
        run_head_spec(spec, _CTX, Path(root))
        return spec.id, None
    except Exception:  # record and continue; the launcher reports failures
        err = traceback.format_exc()
        out = Path(root) / spec.id
        out.mkdir(parents=True, exist_ok=True)
        (out / "error.txt").write_text(err)
        return spec.id, err


def run_heads(cfg: CelebAConfig, specs: list[Spec], root: Path, jobs: int = 1, log=print) -> list[str]:
    """Train every unfinished head spec with `jobs` worker processes; returns ids that failed."""
    from joblib import Parallel, delayed
    todo = [s for s in specs if not is_done(s, root)]
    log(f"heads: {len(specs)} specs, {len(specs) - len(todo)} already done, {len(todo)} to train, {jobs} workers")
    if not todo:
        return []
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    start, failed, done = time.perf_counter(), [], 0
    # big batches so each worker reuses its memory-mapped features; results stream back in order
    for sid, err in Parallel(n_jobs=jobs, batch_size=8, return_as="generator")(
            delayed(_worker_run)(cfg, s, str(root)) for s in todo):
        done += 1
        if err:
            failed.append(sid)
            log(f"  FAILED {sid}: {err.strip().splitlines()[-1]}")
        if done % 200 == 0 or done == len(todo):
            el = time.perf_counter() - start
            log(f"  heads: {done}/{len(todo)} ({el / 60:.1f} min, ~{el / done * (len(todo) - done) / 60:.0f} min left, "
                f"{len(failed)} failed)")
    return failed
