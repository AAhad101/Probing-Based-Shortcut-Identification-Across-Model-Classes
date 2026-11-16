"""Run many ModelSpecs in parallel: torch targets on GPU workers, LR/SVM on CPU workers.

    launch(specs, "artifacts/pilot/stage2", gpus=[0, 1, 2, 3], jobs_per_gpu=2, cpu_workers=8,
           feature_root="artifacts/features")

* Specs whose metrics.json already exists are skipped, so re-running resumes.
* Fixed-extractor features (ResNet, HOG) are precomputed first, in this process.
* Each worker is a separate process (spawn) with its own DatasetBuilder and
  FeatureStore; GPU workers get an explicit device "cuda:<i>".
* With no GPUs (e.g. the Mac) one worker runs the torch specs on the default device.
* Every finished or failed spec appends a line to <out_root>/runs.jsonl; failures
  also write <out_root>/<id>/error.txt and do not stop the other jobs.
* inline=True runs everything sequentially in this process (debugging, tests).
"""

import json
import multiprocessing as mp
import os
import time
import traceback
from collections import Counter
from pathlib import Path

from shortcut_probe.zoo.spec import ModelSpec

# $SP_RUNS_FILE renames it, e.g. one log per Cloud Run task: several tasks appending to one
# object on a Cloud Storage mount would overwrite each other's lines.
RUNS_FILE = os.environ.get("SP_RUNS_FILE", "runs.jsonl")
# Rough seconds per model on one worker, for --dry-run estimates only (measured on the
# 2080 Ti zoo job 25384).
EST_SECONDS = {"cnn": 26, "mlp": 11, "resnet_linear": 26, "lr": 36, "svm": 52}


def plan(specs: list[ModelSpec], out_root: str | Path, gpus=(), jobs_per_gpu: int = 1,
         cpu_workers: int = 4, overwrite: bool = False) -> dict:
    from shortcut_probe.zoo.run import is_done

    todo = [s for s in specs if overwrite or not is_done(s, out_root)]
    gpu_jobs = [s for s in todo if s.uses_gpu]
    cpu_jobs = [s for s in todo if not s.uses_gpu]
    n_gpu_workers = max(1, len(gpus) * jobs_per_gpu)
    est_gpu = sum(EST_SECONDS.get(s.kind, 60) for s in gpu_jobs) / n_gpu_workers
    est_cpu = sum(EST_SECONDS.get(s.kind, 60) for s in cpu_jobs) / max(1, cpu_workers)
    return {
        "total": len(specs), "done": len(specs) - len(todo), "todo": len(todo),
        "gpu_jobs": len(gpu_jobs), "cpu_jobs": len(cpu_jobs),
        "by_kind": dict(Counter(s.kind for s in todo)),
        "est_hours": max(est_gpu, est_cpu) / 3600,
    }


def _log(out_root: Path, lock, entry: dict) -> None:
    line = json.dumps(entry)
    if lock is not None:
        with lock:
            with open(out_root / RUNS_FILE, "a") as f:
                f.write(line + "\n")
    else:
        with open(out_root / RUNS_FILE, "a") as f:
            f.write(line + "\n")
    status = entry["status"]
    extra = ""
    if status == "ok":
        m = entry.get("metrics", {})
        if "reliance" in m:
            extra = f"acc_a {m['acc_a']:.3f} acc_b {m['acc_b']:.3f} reliance {m['reliance']:+.3f}"
        elif "cue_only_acc" in m:
            extra = f"cue_only {m['cue_only_acc']:.3f} removed {m['cue_removed_acc']:.3f}"
    print(f"[{entry['worker']}] {status:6} {entry['id']:45} {entry['seconds']:7.1f}s  {extra}", flush=True)


def _run_and_log(spec: ModelSpec, out_root: Path, builder, store, device, lock, worker: str,
                 overwrite: bool) -> str:
    from shortcut_probe.zoo.run import run_one

    start = time.perf_counter()
    try:
        record = run_one(spec, out_root, builder=builder, feature_store=store, device=device, overwrite=overwrite)
        entry = {"id": spec.id, "status": "ok", "metrics": record["metrics"]}
    except Exception:
        err = traceback.format_exc()
        (out_root / spec.id).mkdir(parents=True, exist_ok=True)
        (out_root / spec.id / "error.txt").write_text(err)
        entry = {"id": spec.id, "status": "failed", "error": err.strip().splitlines()[-1]}
    entry.update(worker=worker, seconds=time.perf_counter() - start)
    _log(out_root, lock, entry)
    return entry["status"]


def _worker(device, queue, out_root: str, feature_root, lock, threads: int, overwrite: bool) -> None:
    import torch
    from threadpoolctl import threadpool_limits

    from shortcut_probe.data.build import DatasetBuilder
    from shortcut_probe.targets import FeatureStore

    torch.set_num_threads(threads)
    threadpool_limits(threads)
    builder = DatasetBuilder()
    store = FeatureStore(feature_root) if feature_root else None
    name = str(device or "default")
    while True:
        item = queue.get()
        if item is None:
            break
        _run_and_log(ModelSpec.from_dict(item), Path(out_root), builder, store, device, lock, name, overwrite)


def _record_lost(todo: list[ModelSpec], out_root: Path, lock, exitcodes: list) -> list[str]:
    """Specs left without metrics.json or error.txt: their worker process died mid-spec
    (e.g. killed for running out of memory), so nothing was logged. Record them as failed."""
    from shortcut_probe.zoo.run import is_done

    lost = [s for s in todo if not is_done(s, out_root) and not (out_root / s.id / "error.txt").exists()]
    dead = [c for c in exitcodes if c not in (0, None)]
    for s in lost:
        msg = (f"no result: the worker process died while running this spec (worker exit codes {dead}; "
               f"negative = killed by that signal, -9 is typical of running out of memory)")
        (out_root / s.id).mkdir(parents=True, exist_ok=True)
        (out_root / s.id / "error.txt").write_text(msg + "\n")
        _log(out_root, lock, {"id": s.id, "status": "failed", "error": msg, "worker": "launcher", "seconds": 0.0})
    return [s.id for s in lost]


def launch(specs: list[ModelSpec], out_root: str | Path, gpus=(), jobs_per_gpu: int = 1, cpu_workers: int = 4,
           feature_root: str | Path | None = None, precompute: bool = True, inline: bool = False,
           builder=None, threads_per_gpu_worker: int = 2, threads_per_cpu_worker: int = 2,
           overwrite: bool = False) -> dict:
    """Run every not-yet-done spec; returns a Counter-like dict of statuses for this call."""
    from shortcut_probe.data.build import DatasetBuilder
    from shortcut_probe.targets import FeatureStore
    from shortcut_probe.zoo.precompute import precompute_features
    from shortcut_probe.zoo.run import is_done

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    todo = [s for s in specs if overwrite or not is_done(s, out_root)]
    ids = [s.id for s in specs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate spec ids")
    info = plan(specs, out_root, gpus, jobs_per_gpu, cpu_workers, overwrite)
    print(f"{info['todo']} to run ({info['gpu_jobs']} GPU, {info['cpu_jobs']} CPU), {info['done']} already done; "
          f"by kind {info['by_kind']}", flush=True)
    if not todo:
        return {}

    builder = builder or DatasetBuilder()
    builder.base  # make sure MNIST is downloaded once, before workers start
    if precompute and feature_root:
        print("precomputing fixed-extractor features ...", flush=True)
        precompute_features(todo, feature_root, builder, device=f"cuda:{gpus[0]}" if gpus else None)

    start = time.perf_counter()
    if inline:
        store = FeatureStore(feature_root) if feature_root else None
        statuses = [_run_and_log(s, out_root, builder, store, None, None, "inline", overwrite) for s in todo]
    else:
        ctx = mp.get_context("spawn")
        lock = ctx.Lock()
        gpu_q, cpu_q = ctx.Queue(), ctx.Queue()
        gpu_jobs = [s for s in todo if s.uses_gpu]
        cpu_jobs = [s for s in todo if not s.uses_gpu]
        gpu_devices = [f"cuda:{g}" for g in gpus for _ in range(jobs_per_gpu)] or [None]
        workers = []
        if gpu_jobs:
            for s in gpu_jobs:
                gpu_q.put(s.to_dict())
            for dev in gpu_devices:
                gpu_q.put(None)
                workers.append(ctx.Process(target=_worker, args=(dev, gpu_q, str(out_root), feature_root, lock,
                                                                 threads_per_gpu_worker, overwrite)))
        if cpu_jobs:
            n_cpu = max(1, min(cpu_workers, len(cpu_jobs)))
            for s in cpu_jobs:
                cpu_q.put(s.to_dict())
            for _ in range(n_cpu):
                cpu_q.put(None)
                workers.append(ctx.Process(target=_worker, args=("cpu", cpu_q, str(out_root), feature_root, lock,
                                                                 threads_per_cpu_worker, overwrite)))
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        _record_lost(todo, out_root, lock, [w.exitcode for w in workers])
        statuses = ["ok" if is_done(s, out_root) else "failed" for s in todo]
    counts = dict(Counter(statuses))
    print(f"finished in {(time.perf_counter() - start) / 60:.1f} min: {counts}", flush=True)
    failed = [s.id for s in todo if not is_done(s, out_root)]
    if failed:
        print(f"FAILED ({len(failed)}), resubmit to retry: {' '.join(failed)}", flush=True)
    return counts
