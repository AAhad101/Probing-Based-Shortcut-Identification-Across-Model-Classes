"""Learn probe images jointly with a multi-task head, through the frozen zoo models.

    .venv/bin/python scripts/learn_probes.py --family colour --variant generator          # full run
    .venv/bin/python scripts/learn_probes.py --family lsb --epochs 1 --out /tmp/timing    # timing pilot

Split (decided 2026-11-15): train on zoo seeds 0-15, validate on seeds 16-19 (spent as a test
set; here they only pick the stopping epoch), main rho grid only. Only differentiable targets
take part: cnn, mlp, resnet_linear, and for LSB the raw-pixel lr and svm; the HOG-based colour
lr / svm are skipped here and scored later (scripts/eval_learned.py).

Variants: generator = ProbeGen's deep linear generator; direct = the pixels are the parameters
(MNTD / Universal Litmus Patterns style), the ablation. anchored_direct / anchored_generator (post-hoc,
2026-11-29): each probe = a real grey MNIST validation digit (k balanced over the classes, rng key 81)
+ a learned change bounded by --anchor-eps (1/255 units), anywhere or only on the digit
(--anchor-mask); keeps the raw-pixel RBF SVMs' kernels, outputs and gradients alive.

Writes <out>/{probes.npy (uint8 [k, 28, 28, 3], best validation epoch), probes_init.npy (before
training), history.json,
config.json, source.pt}. Default <out> = results/learned/<family>_<variant>_k<k>.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from shortcut_probe.learned import VARIANTS, LearnConfig, learn_probes, load_models, select_runs
from shortcut_probe.data.build import DatasetBuilder
from shortcut_probe.learned.generator import ANCHOR_MASKS, QUANTISE
from shortcut_probe.utils.seeding import derive_rng
from shortcut_probe.utils.device import default_device
from shortcut_probe.zoo.zoo import DEV_SEEDS, KINDS, TEST_SEEDS, ZOO_RHOS


KEY_ANCHORS = 81  # rng key: which validation digits anchor the probes


def anchor_images(builder: DatasetBuilder, k: int, seed: int = 0) -> np.ndarray:
    """k real grey MNIST validation digits (no cue), as balanced over the classes as k allows, uint8 [k, 28, 28, 3]."""
    base = builder.base_for("val")
    C = builder.cfg.num_classes
    rng = derive_rng(seed, KEY_ANCHORS, k)
    per = -(-k // C)
    idx = np.concatenate([rng.choice(np.flatnonzero(base.labels == c), size=per, replace=False) for c in range(C)])
    idx = idx[np.argsort(np.tile(np.arange(per), C), kind="stable")][:k]  # interleave classes, then cut
    return np.repeat(base.images[idx][..., None], 3, axis=-1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", required=True, choices=["colour", "lsb"])
    p.add_argument("--variant", default="generator", choices=list(VARIANTS))
    p.add_argument("--k", type=int, default=64, help="number of probes")
    p.add_argument("--zoo", default="artifacts/zoo")
    p.add_argument("--train-seeds", type=int, nargs="*", default=list(DEV_SEEDS))
    p.add_argument("--val-seeds", type=int, nargs="*", default=list(TEST_SEEDS))
    p.add_argument("--kinds", nargs="*", default=list(KINDS), help="target kinds (non-differentiable ones are skipped)")
    p.add_argument("--rhos", type=float, nargs="*", default=list(ZOO_RHOS),
                   help="rho levels to use (default: the MNIST zoo grid; CIFAR: 0.6 0.8 0.9 0.95 0.98)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-models", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--probe-lr", type=float, default=None, help="latent codes / pixels (default: --lr)")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--head-layers", type=int, default=1,
                   help="hidden layers of the training reader (ProbeGen's: --head-layers 5 --hidden 256)")
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--quantise", default="ste", choices=list(QUANTISE))
    p.add_argument("--anchor-eps", type=float, default=2.0, help="anchored_*: max change, in 1/255 units")
    p.add_argument("--anchor-mask", default="all", choices=list(ANCHOR_MASKS), help="anchored_*: where it may change")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="use only the first N training / validation models (smoke runs)")
    p.add_argument("--preload", action="store_true", help="keep every model on the GPU (faster, more memory)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = default_device()
    store = device if args.preload else torch.device("cpu")
    out = Path(args.out or f"results/learned/{args.family}_{args.variant}_k{args.k}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = LearnConfig(variant=args.variant, k=args.k, epochs=args.epochs, batch_models=args.batch_models, lr=args.lr,
                      probe_lr=args.probe_lr, hidden=args.hidden, head_layers=args.head_layers, lam=args.lam, weight_decay=args.weight_decay,
                      quantise=args.quantise, patience=args.patience, seed=args.seed,
                      anchor_eps=args.anchor_eps, anchor_mask=args.anchor_mask)
    anchors = anchor_images(DatasetBuilder(), args.k, args.seed) if args.variant.startswith("anchored_") else None

    start = time.perf_counter()
    sets = {}
    for name, seeds in (("train", args.train_seeds), ("val", args.val_seeds)):
        runs = select_runs(args.zoo, args.family, seeds, kinds=args.kinds, rhos=args.rhos)
        if args.limit:
            runs = runs[:: max(1, len(runs) // args.limit)][: args.limit]
        models, meta, skipped = load_models(runs, device, store)
        kinds = dict(zip(*np.unique(meta["kind"], return_counts=True))) if models else {}
        print(f"{name}: {len(models)} differentiable models, seeds {sorted(set(seeds))}, "
              f"by kind {({k: int(v) for k, v in kinds.items()})}, {skipped} skipped (not differentiable)", flush=True)
        sets[name] = (models, meta)
    print(f"loaded in {time.perf_counter() - start:.0f}s; {args.family} / {args.variant} / k={args.k} on {device}",
          flush=True)

    res = learn_probes(*sets["train"], *sets["val"], cfg, args.family, device, store,
                       log=lambda s: print(s, flush=True), anchors=anchors)
    np.save(out / "probes.npy", res["probes"])
    np.save(out / "probes_init.npy", res["initial_probes"])
    torch.save(res["source_state"], out / "source.pt")
    (out / "history.json").write_text(json.dumps(res["history"], indent=1))
    (out / "config.json").write_text(json.dumps(
        {"family": args.family, "zoo": args.zoo, "train_seeds": args.train_seeds, "val_seeds": args.val_seeds,
         "kinds": args.kinds, "rhos": args.rhos, "n_train": len(sets["train"][0]), "n_val": len(sets["val"][0]),
         "best_epoch": res["best_epoch"], "best": res["best"], "device": str(device), **res["config"]}, indent=1))
    secs = [h["seconds"] for h in res["history"]]
    print(f"best epoch {res['best_epoch']}: {res['best']}")
    print(f"{len(secs)} epochs, {np.mean(secs):.0f}s per epoch, {time.perf_counter() - start:.0f}s in total; "
          f"written to {out}")


if __name__ == "__main__":
    main()
