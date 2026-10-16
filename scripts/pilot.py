"""Run pilot Stage 1 (cue-only learnability) or Stage 2 (rho sweep).

Cluster (4x 2080 Ti):
    uv run python scripts/pilot.py --stage 1 --gpus 0 1 2 3 --jobs-per-gpu 2 --cpu-workers 8
    uv run python scripts/pilot.py --stage 2 --gpus 0 1 2 3 --jobs-per-gpu 2 --cpu-workers 8
Mac / quick check:
    uv run python scripts/pilot.py --stage 1 --kinds lr --families lsb --inline
Plan only:
    uv run python scripts/pilot.py --stage 2 --dry-run
Extra rho values for Stage 2 (added to the same stage2 folder and summary):
    uv run python scripts/pilot.py --stage 2 --rhos 0.995 0.998 0.999 ...

Re-running the same command resumes: finished models (metrics.json present) are skipped.
Outputs: <out>/stage<N>/<model id>/{model/, metrics.json}, <out>/stage<N>/runs.jsonl.
Summarise with scripts/summarise_pilot.py.
"""

import argparse

from shortcut_probe.data.config import load_config
from shortcut_probe.zoo import launch, plan
from shortcut_probe.zoo.pilot import STAGES


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", type=int, choices=sorted(STAGES), required=True)
    p.add_argument("--out", default="artifacts/pilot")
    p.add_argument("--features", default="artifacts/features", help="FeatureStore root ('' to disable)")
    p.add_argument("--gpus", type=int, nargs="*", default=[], help="CUDA device ids; none = default device")
    p.add_argument("--jobs-per-gpu", type=int, default=1)
    p.add_argument("--cpu-workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=2, help="CPU threads per worker")
    p.add_argument("--families", nargs="*", default=None)
    p.add_argument("--kinds", nargs="*", default=None)
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    p.add_argument("--rhos", type=float, nargs="*", default=None, help="stage 2 only: rho values to run")
    p.add_argument("--limit", type=int, default=None, help="only the first N specs (smoke test)")
    p.add_argument("--inline", action="store_true", help="run sequentially in this process")
    p.add_argument("--overwrite", action="store_true", help="retrain finished models")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    num_mappings = load_config().num_mappings
    kwargs = {"num_mappings": num_mappings}
    if args.seeds:
        kwargs["seeds"] = tuple(args.seeds)
    if args.rhos:
        if args.stage != 2:
            p.error("--rhos only applies to --stage 2")
        kwargs["rhos"] = tuple(args.rhos)
    specs = STAGES[args.stage](**kwargs)
    if args.families:
        specs = [s for s in specs if s.family in args.families]
    if args.kinds:
        specs = [s for s in specs if s.kind in args.kinds]
    if args.limit:
        specs = specs[: args.limit]

    out = f"{args.out}/stage{args.stage}"
    if args.dry_run:
        info = plan(specs, out, args.gpus, args.jobs_per_gpu, args.cpu_workers, args.overwrite)
        print(f"stage {args.stage}: {info['total']} specs, {info['done']} done, {info['todo']} to run "
              f"({info['gpu_jobs']} GPU / {info['cpu_jobs']} CPU)")
        print(f"by kind: {info['by_kind']}")
        print(f"rough estimate: {info['est_hours']:.1f} h (EST_SECONDS in zoo/launch.py; update after Stage 4)")
        for s in specs[:5]:
            print("  e.g.", s.id)
        return

    launch(specs, out, gpus=args.gpus, jobs_per_gpu=args.jobs_per_gpu, cpu_workers=args.cpu_workers,
           feature_root=args.features or None, inline=args.inline, threads_per_gpu_worker=args.threads,
           threads_per_cpu_worker=args.threads, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
