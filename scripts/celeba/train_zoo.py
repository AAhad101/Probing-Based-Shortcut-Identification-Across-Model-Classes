"""CelebA steps 3-5: train zoo models (resumes: finished models are skipped).

    .venv/bin/python scripts/celeba/train_zoo.py --part pilot --jobs 38      # wide rho grid, pilot seeds
    .venv/bin/python scripts/celeba/train_zoo.py --part heads --jobs 38      # backbone x head zoo (CPU)
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/celeba/train_zoo.py --part finetune --shard 0 --nshards 4
    .venv/bin/python scripts/celeba/train_zoo.py --part ood --jobs 38        # unseen backbone(s), out-of-zoo test
    .venv/bin/python scripts/celeba/train_zoo.py --part heads --dry-run      # counts only

Heads train on cached features (needs extract_features.py). Fine-tuning reads images; with
--nshards n, shard i trains specs i, i+n, i+2n, ... so n processes (one per GPU) split the work.
Exits 1 if any model failed (traceback in <root>/<id>/error.txt).
"""

import argparse
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

from shortcut_probe.celeba.attrs import load_attr_table
from shortcut_probe.celeba.config import load_config
from shortcut_probe.celeba.zoo import Context, is_done, part_root, run_ft_spec, run_heads, zoo_specs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--part", required=True, choices=["heads", "pilot", "finetune", "ood"])
    p.add_argument("--seeds", type=int, nargs="*", default=None, help="override the part's seeds")
    p.add_argument("--kinds", nargs="*", default=None, help="only these kinds (e.g. clip_b32_svm resnet50_ft)")
    p.add_argument("--root", default=None, help="output root (default: <out_dir>/{zoo,zoo_ft,pilot})")
    p.add_argument("--jobs", type=int, default=1, help="head worker processes")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--workers", type=int, default=8, help="DataLoader workers per fine-tune process")
    p.add_argument("--image-source", default=None)
    p.add_argument("--keep-weights", default=None, help="save fine-tuned weights (fp16) to this directory")
    p.add_argument("--max-epochs", type=int, default=None, help="fine-tune epoch cap override (smoke tests)")
    p.add_argument("--limit", type=int, default=None, help="only the first N specs (smoke tests)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-cpu", action="store_true",
                   help="finetune only: allow training on CPU/MPS (smoke tests); by default it refuses (exit 3)")
    args = p.parse_args()

    cfg = load_config(args.config)
    root = Path(args.root) if args.root else part_root(cfg, args.part)
    specs = zoo_specs(cfg, args.part, args.seeds)
    if args.kinds:
        specs = [s for s in specs if s.kind in args.kinds]
    if args.part == "finetune":
        specs = specs[args.shard::args.nshards]
    if args.limit:
        specs = specs[: args.limit]
    done = sum(is_done(s, root) for s in specs)
    print(f"{args.part}: {len(specs)} specs ({done} done) -> {root}", flush=True)
    for kind, n in sorted(Counter(s.kind for s in specs).items()):
        print(f"  {kind:16} {n}")
    if args.dry_run:
        return

    if args.part in ("heads", "pilot", "ood"):
        failed = run_heads(cfg, specs, root, args.jobs, log=lambda s: print(s, flush=True))
    else:
        from shortcut_probe.celeba.images import ImageSource, find_image_source
        from shortcut_probe.utils.device import default_device
        device = default_device()
        if device.type != "cuda" and not args.allow_cpu:
            # default_device silently falls back to CPU when CUDA breaks (e.g. a crashed GPU on the node);
            # fine-tuning ResNet-50 on CPU would take days, so stop instead.
            print(f"finetune: device is {device}, not CUDA -- refusing to fine-tune on CPU (--allow-cpu to override)",
                  file=sys.stderr)
            sys.exit(3)
        table = load_attr_table(cfg.data_dir)
        ctx = Context(cfg, table)
        source = ImageSource(args.image_source or find_image_source(cfg.data_dir), cfg.image_size)
        todo = [s for s in specs if not is_done(s, root)]
        print(f"finetune shard {args.shard}/{args.nshards} on {device}: {len(todo)} to train", flush=True)
        failed, start = [], time.perf_counter()
        for i, spec in enumerate(todo):
            t = time.perf_counter()
            print(f"[{i + 1}/{len(todo)}] {spec.id}", flush=True)
            try:
                rec = run_ft_spec(spec, ctx, root, source, device, args.workers, args.keep_weights,
                                  max_epochs=args.max_epochs, log=lambda s: print(s, flush=True))
                m = rec["metrics"]
                print(f"  done in {(time.perf_counter() - t) / 60:.1f} min: reliance {m['reliance']:.3f} "
                      f"worst-group {m['worst_group']:.3f} acc_b {m['acc_b']:.3f}", flush=True)
            except Exception:
                failed.append(spec.id)
                (root / spec.id).mkdir(parents=True, exist_ok=True)
                (root / spec.id / "error.txt").write_text(traceback.format_exc())
                print(f"  FAILED {spec.id}:\n{traceback.format_exc()}", flush=True)
            el = time.perf_counter() - start
            print(f"  shard elapsed {el / 60:.0f} min, ~{el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left", flush=True)
    if failed:
        print(f"{len(failed)} failed, e.g. {failed[:5]}", file=sys.stderr)
        sys.exit(1)
    print("all models finished", flush=True)


if __name__ == "__main__":
    main()
