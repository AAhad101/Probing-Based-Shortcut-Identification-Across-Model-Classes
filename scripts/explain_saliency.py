"""Idea 2: Grad-CAM-style saliency on the learned probes (post-hoc, training seeds only).

    .venv/bin/python scripts/explain_saliency.py --run results/learned/colour_generator_k64
    SP_DATASET=cifar .venv/bin/python scripts/explain_saliency.py --run results/cifar/learned/colour_generator_k64 \
        --zoo artifacts/cifar_zoo --train-seeds 0 1 2 3 4 5 6 7 --rhos 0.6 0.8 0.9 0.95 0.98 \
        --hparams results/cifar/final/chosen_hparams.json

The learned probes' own reader was discarded after training, so a differentiable head (lr, mlp
or mtl; default mtl) is fitted on the learned-probe descriptors of the training-seed models with
its fixed hyperparameters, exactly as eval_learned.py fits it. Then, for every differentiable
training-seed model (HOG colour LR / SVM have no gradient), explain.probe_saliency gives
d log p(predicted mapping) / d probe pixel. Nothing is trained except that head; no test seed
is used.

Writes <out> (default <run>/saliency_<head>):
  per_model.csv            id, kind, rho, seed, mapping true / explained, per-probe |grad| share stats
  saliency.npz             per_probe [N, k] (sum |grad| per probe), mean |grad| maps per kind [kinds, k, 28, 28],
                           full gradients of the showcase models (first seed, mapping 0, every kind x rho)
  summary.md, top_probes.png (most salient probes + their saliency maps, per kind, highest rho),
  probe_importance.png (mean per-probe |grad| share by kind)
"""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from shortcut_probe.explain import DIFFERENTIABLE_HEADS, fit_head, probe_saliency, saliency_summary, to_torch
from shortcut_probe.explain.heads import mapping_classes
from shortcut_probe.learned import select_runs, to_diff
from shortcut_probe.probes import extract_descriptors, featurize
from shortcut_probe.targets import load_target
from shortcut_probe.utils.device import default_device
from shortcut_probe.zoo.zoo import DEV_SEEDS, KINDS, ZOO_RHOS

INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def fig_top_probes(probes, show: dict, family: str, out: Path, n_top: int = 6) -> None:
    """Per kind (row blocks, highest rho): the n_top most salient probes, their |grad| maps and
    |grad x pixel| maps (plain gradients pile up on pixels that are always black in training)."""
    kinds = [k for k in KINDS if k in show]
    if not kinds:
        return
    labels = ["probe", "|grad|", "|grad × pixel|"] + (["bit-plane"] if family == "lsb" else [])
    n = len(labels)
    fig, axes = plt.subplots(n * len(kinds), n_top, figsize=(1.3 * n_top + 0.6, 1.3 * n * len(kinds) + 0.6),
                             facecolor=SURFACE, squeeze=False)
    for a, k in enumerate(kinds):
        grad, info = show[k]
        absg = np.abs(grad)
        gxi = np.abs(grad * probes.astype(np.float32) / 255.0)
        order = np.argsort(absg.reshape(len(absg), -1).sum(1))[::-1][:n_top]
        r0 = n * a
        for b, p in enumerate(order):
            axes[r0, b].imshow(probes[p])
            axes[r0, b].set_title(f"probe {p}", fontsize=6, color=INK2)
            axes[r0 + 1, b].imshow(absg[p].sum(2), cmap="magma")
            axes[r0 + 2, b].imshow(gxi[p].sum(2), cmap="magma")
            if family == "lsb":
                axes[r0 + 3, b].imshow((probes[p] & 1).astype(float).mean(2), cmap="Greys", vmin=0, vmax=1)
        name = k.replace("resnet_linear", "resnet")
        for j, lab in enumerate(labels):
            axes[r0 + j, 0].set_ylabel(lab if j else f"{name}  (ρ {info['rho']:g}, rel {info['reliance']:.2f})\n{lab}",
                                       fontsize=6)
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
    seed = next(iter(show.values()))[1]["seed"]
    fig.suptitle(f"{family}: most salient learned probes for one model per kind (seed {seed}, mapping 0)\n"
                 "saliency = d log p(predicted mapping) / d pixel, summed over RGB", fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (1.3 * n * len(kinds) + 0.6)))
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_importance(per_probe: np.ndarray, kind: np.ndarray, family: str, out: Path) -> None:
    share = per_probe / np.maximum(per_probe.sum(1, keepdims=True), 1e-30)
    kinds = [k for k in KINDS if k in set(kind)]
    grid = np.stack([share[kind == k].mean(0) for k in kinds])
    order = np.argsort(grid.mean(0))[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(kinds) + 1.2), facecolor=SURFACE)
    im = ax.imshow(grid[:, order], aspect="auto", cmap="Blues")
    ax.set_yticks(range(len(kinds)), [k.replace("resnet_linear", "resnet") for k in kinds], fontsize=8)
    ax.set_xticks(range(len(order)), order, fontsize=5)
    ax.set_xlabel("probe index (sorted by mean share)", fontsize=8)
    fig.colorbar(im, ax=ax, label="share of |grad|", shrink=0.8)
    ax.set_title(f"{family}: share of the saliency carried by each learned probe, mean over models of each kind "
                 f"(uniform = {1 / per_probe.shape[1]:.3f})", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="output directory of scripts/learn_probes.py")
    p.add_argument("--zoo", default="artifacts/zoo")
    p.add_argument("--train-seeds", type=int, nargs="*", default=list(DEV_SEEDS))
    p.add_argument("--rhos", type=float, nargs="*", default=list(ZOO_RHOS))
    p.add_argument("--hparams", default="results/final/chosen_hparams.json")
    p.add_argument("--head", default="mtl", choices=list(DIFFERENTIABLE_HEADS))
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    family, probes = cfg["family"], np.load(run / "probes.npy")
    out = Path(args.out or run / f"saliency_{args.head}")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device) if args.device else default_device()
    hp = json.loads(Path(args.hparams).read_text())["families"][family][args.head]

    runs = select_runs(args.zoo, family, args.train_seeds, rhos=args.rhos)
    if not runs:
        raise SystemExit(f"{family}: no models under {args.zoo} for seeds {args.train_seeds}")
    print(f"{family}: fitting the {args.head} head on {len(runs)} training-seed models (learned probes, k={len(probes)})",
          flush=True)
    logp, meta = extract_descriptors(runs, {"learned": probes}, device=device)
    x = featurize(logp["learned"], "logp")
    fitted = fit_head(args.head, hp, x, meta["mapping_id"].astype(int), meta["reliance"].astype(float))
    head = to_torch(fitted["mapping"], args.head, "mapping")
    classes = mapping_classes(fitted["mapping"], args.head)

    rows, per_probe, maps, show, full = [], [], {}, {}, {}
    show_seed = min(args.train_seeds)
    top_rho = max(args.rhos)
    start = time.perf_counter()
    for i, run_dir in enumerate(runs):
        rec = json.loads((run_dir / "metrics.json").read_text())
        s = rec["spec"]
        diff = to_diff(load_target(run_dir / "model", device=device), device)
        if diff is None:
            continue
        res = probe_saliency(diff, head, probes, device=device)
        summ = saliency_summary(res["grad"])
        share = summ["per_probe"] / max(summ["per_probe"].sum(), 1e-30)
        rows.append({"id": rec["id"], "kind": s["kind"], "rho": s["rho"], "seed": s["seed"],
                     "mapping_true": int(s["mapping_id"]), "mapping_explained": int(classes[res["col"]]),
                     "reliance": rec["metrics"]["reliance"], "top1_share": float(share.max()),
                     "top8_share": float(np.sort(share)[::-1][:8].sum()),
                     "total_abs_grad": float(summ["per_probe"].sum())})
        per_probe.append(summ["per_probe"])
        acc = maps.setdefault(s["kind"], [np.zeros_like(summ["maps"]), 0])
        acc[0] += summ["maps"] / max(summ["maps"].sum(), 1e-30)
        acc[1] += 1
        if int(s["seed"]) == show_seed and int(s["mapping_id"]) == 0:
            full[rec["id"]] = res["grad"]
            if abs(s["rho"] - top_rho) < 1e-9:
                show[s["kind"]] = (res["grad"], {"rho": s["rho"], "reliance": rec["metrics"]["reliance"],
                                                 "seed": s["seed"]})
        if (len(rows)) % 100 == 0:
            print(f"  saliency: {len(rows)} models ({time.perf_counter() - start:.0f}s)", flush=True)
    if not rows:
        raise SystemExit("no differentiable models")
    per_probe = np.stack(per_probe)
    kind = np.array([r["kind"] for r in rows])
    kinds = [k for k in KINDS if k in maps]
    np.savez_compressed(out / "saliency.npz", per_probe=per_probe, ids=np.array([r["id"] for r in rows]),
                        kinds=np.array(kinds), mean_maps=np.stack([maps[k][0] / maps[k][1] for k in kinds]),
                        showcase_ids=np.array(list(full)),
                        showcase_grads=np.stack(list(full.values())) if full else np.zeros((0,)), probes=probes)
    with open(out / "per_model.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig_top_probes(probes, show, family, out / "top_probes.png")
    fig_importance(per_probe, kind, family, out / "probe_importance.png")

    agree = np.array([r["mapping_true"] == r["mapping_explained"] for r in rows])
    lines = [f"# Learned-probe saliency (idea 2, post-hoc) — {family}, {cfg['variant']}, k = {len(probes)}", "",
             f"Head {args.head} (fixed hyperparameters from {args.hparams}) fitted on the learned-probe descriptors of "
             f"{len(runs)} training-seed models (seeds {sorted(set(args.train_seeds))}); saliency = "
             "d log p(predicted mapping) / d pixel for each differentiable model. These are the head's training "
             "models: this explains what it uses, it does not measure accuracy.", "",
             "| kind | models | explained mapping = true | top-1 probe share | top-8 probe share |",
             "|---|---|---|---|---|"]
    for k in kinds + ["all"]:
        m = np.ones(len(rows), bool) if k == "all" else kind == k
        lines.append(f"| {k} | {int(m.sum())} | {agree[m].mean():.2f} | "
                     f"{np.mean([r['top1_share'] for r, mm in zip(rows, m) if mm]):.3f} | "
                     f"{np.mean([r['top8_share'] for r, mm in zip(rows, m) if mm]):.3f} |")
    lines += ["", f"Uniform share per probe = {1 / len(probes):.3f} (top-8 uniform = {8 / len(probes):.3f}).", ""]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
