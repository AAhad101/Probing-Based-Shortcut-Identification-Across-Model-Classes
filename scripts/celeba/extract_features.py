"""CelebA step 2: frozen-backbone features for all images (one decoding pass) and for the probes.

    .venv/bin/python scripts/celeba/extract_features.py                         # cfg.backbones
    .venv/bin/python scripts/celeba/extract_features.py --backbones resnet50 --limit 2000   # smoke test

Writes <out_dir>/features/<backbone>.npy (float16 [202599, dim]) and
<out_dir>/features/probes_<backbone>_k<k>_s<seed>.npz. Finished files are skipped. Needs the probe
file from prepare.py. --limit N only embeds the first N images into a separate *_limitN file
(for timing; the zoo never reads it).
"""

import argparse
import time

import torch

from shortcut_probe.celeba.attrs import load_attr_table
from shortcut_probe.celeba.backbones import build_backbone
from shortcut_probe.celeba.config import load_config
from shortcut_probe.celeba.features import (embed, extract_all, feature_path, probe_feature_path,
                                            save_probe_features)
from shortcut_probe.celeba.images import ImageSource, find_image_source
from shortcut_probe.celeba.probes import load_probes, probes_path
from shortcut_probe.utils.device import default_device


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--backbones", nargs="*", default=None)
    p.add_argument("--image-source", default=None, help="zip or folder (default: found in data_dir); e.g. a copy on scratch")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    names = args.backbones or list(cfg.backbones)
    device = default_device()
    table = load_attr_table(cfg.data_dir)
    source = ImageSource(args.image_source or find_image_source(cfg.data_dir), cfg.image_size)
    print(f"device {device}; backbones {names}; {len(table)} images from {source.source}", flush=True)

    probes = load_probes(probes_path(cfg))
    backbones = {}
    for name in names:
        t = time.perf_counter()
        backbones[name] = build_backbone(name).to(device)
        print(f"loaded {name} ({backbones[name].dim}-d) in {time.perf_counter() - t:.0f}s", flush=True)
        ppath = probe_feature_path(cfg, name)
        if not ppath.exists() and args.limit is None:
            save_probe_features(ppath, {k: embed(backbones[name], v, device) for k, v in probes.items()})
            print(f"probe features -> {ppath}", flush=True)

    files = table.files[: args.limit] if args.limit else table.files
    paths = {n: feature_path(cfg, n) for n in names}
    if args.limit:
        paths = {n: p.with_name(f"{p.stem}_limit{args.limit}.npy") for n, p in paths.items()}
    t = time.perf_counter()
    extract_all(source, files, backbones, paths, device, args.batch, args.workers,
                log=lambda s: print(s, flush=True))
    print(f"done in {(time.perf_counter() - t) / 60:.1f} min", flush=True)
    if torch.cuda.is_available():
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB")


if __name__ == "__main__":
    main()
