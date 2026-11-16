"""Train (part of) the model zoo: every (family, target, mapping, rho, seed) combination.

Ada (whole node):
    .venv/bin/python scripts/zoo.py --seeds 0 1 2 3 --gpus 0 1 2 3 --jobs-per-gpu 2 --cpu-workers 8
Plan only:
    .venv/bin/python scripts/zoo.py --seeds 0 1 2 3 --dry-run

Default rho values: the zoo grid (0.95, 0.98, 0.99, 0.995, 0.998) plus the extra 1.0
(--no-extra drops it). Seeds 0-3 x 4 mappings x 6 rho x 5 targets x 2 families = 960 models.
Re-running resumes. Outputs: <out>/<model id>/{model/, metrics.json}, <out>/runs.jsonl.
Summarise with:
    .venv/bin/python scripts/summarise_pilot.py --stage 2 --runs artifacts/zoo --out results/zoo
"""

import argparse

from shortcut_probe.data.config import load_config
from shortcut_probe.zoo import launch, plan
from shortcut_probe.zoo.zoo import EXTRA_RHOS, KINDS, ZOO_RHOS, ZOO_SEEDS, shard, zoo_specs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="*", default=list(ZOO_SEEDS))
    p.add_argument("--families", nargs="*", default=["colour", "lsb"])
    p.add_argument("--kinds", nargs="*", default=list(KINDS))
    p.add_argument("--rhos", type=float, nargs="*", default=None, help=f"default: {ZOO_RHOS} + {EXTRA_RHOS}")
    p.add_argument("--no-extra", action="store_true", help="skip the extra rho = 1.0 level")
    p.add_argument("--out", default="artifacts/zoo")
    p.add_argument("--features", default="artifacts/features", help="FeatureStore root ('' to disable)")
    p.add_argument("--gpus", type=int, nargs="*", default=[])
    p.add_argument("--jobs-per-gpu", type=int, default=1)
    p.add_argument("--cpu-workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--inline", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--shard", default=None, help="i/n: run every n-th spec starting at i (parallel cloud tasks)")
    args = p.parse_args()

    rhos = tuple(args.rhos) if args.rhos else ZOO_RHOS + (() if args.no_extra else EXTRA_RHOS)
    specs = zoo_specs(seeds=tuple(args.seeds), families=tuple(args.families), kinds=tuple(args.kinds),
                      rhos=rhos, num_mappings=load_config().num_mappings)
    if args.shard:
        specs = shard(specs, args.shard)
    if args.dry_run:
        info = plan(specs, args.out, args.gpus, args.jobs_per_gpu, args.cpu_workers, args.overwrite)
        print(f"zoo: {info['total']} specs (seeds {args.seeds}, rho {rhos}), {info['done']} done, "
              f"{info['todo']} to run ({info['gpu_jobs']} GPU / {info['cpu_jobs']} CPU); by kind {info['by_kind']}")
        print(f"rough estimate: {info['est_hours']:.1f} h")
        return
    counts = launch(specs, args.out, gpus=args.gpus, jobs_per_gpu=args.jobs_per_gpu, cpu_workers=args.cpu_workers,
           feature_root=args.features or None, inline=args.inline, threads_per_gpu_worker=args.threads,
           threads_per_cpu_worker=args.threads, overwrite=args.overwrite)
    if counts.get("failed"):
        raise SystemExit(1)  # make the job's exit status show that some models failed


if __name__ == "__main__":
    main()
