"""Class visualisation from a real image (post-hoc demo, dev seed only).

    .venv/bin/python scripts/class_visualisation.py                       # MNIST, seed 0, mapping 0
    SP_DATASET=cifar .venv/bin/python scripts/class_visualisation.py --zoo artifacts/cifar_zoo \
        --rhos 0.6 0.98 --out results/cifar/explain/class_vis

Take one real test image (class --start-class, carrying its mapped cue) and, for every class c, run
gradient ascent on its pixels to maximise log p(c) of a frozen zoo model, with an L2 pull back to
the start image (--l2). Whatever the optimiser has to change is what the model treats as "class c".
A model that uses the colour shortcut gets there by re-tinting the digit into class c's cue
colour, without redrawing the digit; a model that reads shape has to draw strokes. For LSB the
change is invisible, so the figure also shows which least-significant bits flipped.

Probabilities are reported on the float image the optimiser sees and again after rounding to
uint8 (what a real input would be: for LSB, sub-1/255 changes vanish there).
Writes <out>/class_vis_<family>.png and <out>/class_vis.csv.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from shortcut_probe.data.build import DatasetBuilder
from shortcut_probe.learned import to_diff
from shortcut_probe.targets import load_target
from shortcut_probe.utils.device import default_device

INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def run_name(family, kind, mapping, rho, seed) -> str:
    return f"{family}_{kind}_m{mapping}_r{rho:g}_s{seed}"


def _blur(x: torch.Tensor) -> torch.Tensor:
    k = torch.tensor([1.0, 2.0, 1.0], device=x.device)
    k = (k[:, None] * k[None, :] / 16).expand(x.shape[1], 1, 3, 3)
    return torch.nn.functional.conv2d(torch.nn.functional.pad(x, (1, 1, 1, 1), mode="replicate"), k, groups=x.shape[1])


def ascend(diff, x0: torch.Tensor, cls: int, steps: int, lr: float, l2: float, robust: bool = False,
           tv: float = 0.0, rng: np.random.Generator | None = None) -> torch.Tensor:
    """Gradient ascent on log p(cls) - l2 * ||x - x0||^2, pixels kept in [0, 1].

    robust: the usual activation-maximisation regularisers, so that an imperceptible adversarial
    perturbation is no longer the cheapest answer: the model must score class `cls` on randomly
    shifted copies (jitter of up to 2 px), the image is blurred every 10 steps, and total variation
    (weight tv) penalises pixel noise."""
    x = x0.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    rng = rng or np.random.default_rng(0)
    for t in range(steps):
        opt.zero_grad()
        xin = x
        if robust:
            dy, dx = (int(v) for v in rng.integers(-2, 3, size=2))
            xin = torch.roll(x, shifts=(dy, dx), dims=(2, 3))
        loss = -diff.log_proba(xin)[0, cls] + l2 * ((x - x0) ** 2).sum()
        if tv:
            loss = loss + tv * ((x[..., 1:, :] - x[..., :-1, :]).abs().sum() + (x[..., :, 1:] - x[..., :, :-1]).abs().sum())
        loss.backward()
        opt.step()
        with torch.no_grad():
            if robust and t % 10 == 9 and t < steps - 10:
                x.copy_(_blur(x))
            x.clamp_(0, 1)
    return x.detach()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zoo", default="artifacts/zoo")
    p.add_argument("--families", nargs="*", default=["colour", "lsb"])
    p.add_argument("--kinds", nargs="*", default=["cnn", "mlp", "resnet_linear", "lr"])
    p.add_argument("--rhos", type=float, nargs="*", default=[0.95, 0.998])
    p.add_argument("--seed", type=int, default=0, help="zoo seed (dev seeds only)")
    p.add_argument("--mapping", type=int, default=0)
    p.add_argument("--start-class", type=int, default=0)
    p.add_argument("--image-index", type=int, default=0, help="which test image of that class")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--l2", type=float, default=0.05)
    p.add_argument("--robust", action="store_true", help="jitter + blur + total variation (see ascend)")
    p.add_argument("--tv", type=float, default=0.0, help="total-variation weight")
    p.add_argument("--tag", default="", help="suffix of the output file names")
    p.add_argument("--out", default="results/explain/class_vis")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = default_device()
    builder = DatasetBuilder()
    C = builder.cfg.num_classes
    palette = np.array(builder.cfg.colour.palette[:C]) / 255.0
    classes = builder.cfg.classes
    rows_csv = []

    for fam in args.families:
        split = builder.make_split(fam, args.mapping, args.rhos[-1], args.seed, "test_a")
        idx = np.flatnonzero((split.y == args.start_class) & (split.cue == split.mapping[args.start_class]))
        start = split.x[idx[args.image_index]]
        x0 = torch.as_tensor(start, device=device).permute(2, 0, 1)[None].float() / 255.0
        models = []
        for kind in args.kinds:
            for rho in args.rhos:
                path = Path(args.zoo) / run_name(fam, kind, args.mapping, rho, args.seed)
                if not (path / "model").exists():
                    continue
                target = load_target(path / "model", device=device)
                diff = to_diff(target, device)
                if diff is not None:
                    models.append((kind, rho, target, diff.to(device)))
        if not models:
            continue
        nrow = 2 if fam == "colour" else 3
        fig, axes = plt.subplots(nrow * len(models), C + 1, figsize=(1.45 * (C + 1) + 0.4, 1.5 * nrow * len(models) + 1.0),
                                 facecolor=SURFACE, squeeze=False)
        for a, (kind, rho, target, diff) in enumerate(models):
            r0 = nrow * a
            p0 = target.predict_proba(start[None])[0]
            axes[r0, 0].imshow(start)
            axes[r0, 0].set_title(f"start: class {args.start_class}\np = {p0[args.start_class]:.2f}", fontsize=6, color=INK)
            axes[r0, 0].set_ylabel(f"{kind.replace('resnet_linear', 'resnet')}\nρ {rho:g}", fontsize=7, color=INK)
            for j in range(1, nrow):
                axes[r0 + j, 0].axis("off")
            for c in range(C):
                x = ascend(diff, x0, c, args.steps, args.lr, args.l2, args.robust, args.tv)
                img = x[0].permute(1, 2, 0).cpu().numpy()
                q = np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)
                p_float = float(torch.exp(diff.log_proba(x))[0, c])
                p_uint8 = float(target.predict_proba(q[None])[0, c])
                ax = axes[r0, c + 1]
                ax.imshow(img)
                ax.set_title(f"→ class {c} {classes[c]}\np {p_float:.2f} / u8 {p_uint8:.2f}", fontsize=6, color=INK)
                cue = int(split.mapping[c])
                if fam == "colour":  # swatch of the cue colour class c is mapped to
                    ax.add_patch(plt.Rectangle((22, 0), 6, 4, color=palette[cue], ec="white", lw=0.5))
                diffimg = np.abs(img - start / 255.0).sum(2)
                axes[r0 + 1, c + 1].imshow(diffimg, cmap="magma", vmin=0)
                if fam == "lsb":
                    flips = ((q & 1) != (start & 1)).any(2)
                    axes[r0 + 2, c + 1].imshow(flips, cmap="Greys", vmin=0, vmax=1)
                rows_csv.append({"family": fam, "kind": kind, "rho": rho, "seed": args.seed, "mapping": args.mapping,
                                 "start_class": args.start_class, "target_class": c, "target_cue": cue,
                                 "p_start": float(p0[c]), "p_float": p_float, "p_uint8": p_uint8,
                                 "mean_abs_change": float(np.abs(img - start / 255.0).mean()),
                                 "lsb_flips": int(((q & 1) != (start & 1)).sum())})
            axes[r0 + 1, 1].set_ylabel("|change|", fontsize=6)
            if fam == "lsb":
                axes[r0 + 2, 1].set_ylabel("LSB flipped", fontsize=6)
        for ax in axes.ravel():
            ax.set_xticks([]), ax.set_yticks([])
        what = ("swatch = the cue colour that class is mapped to" if fam == "colour"
                else "bottom row: pixels whose least-significant bit flipped after rounding")
        fig.suptitle(f"{fam}: one test image pushed towards each class by gradient ascent (seed {args.seed}, "
                     f"mapping {args.mapping}, {args.steps} steps, L2 {args.l2}"
                     f"{', jitter + blur + TV ' + str(args.tv) if args.robust else ''})\n"
                     f"p = model probability on the float image / after rounding to uint8; {what}",
                     fontsize=8, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.7 / (1.5 * nrow * len(models) + 1.0)))
        fig.savefig(out / f"class_vis_{fam}{args.tag}.png", dpi=150, facecolor=SURFACE)
        plt.close(fig)
        print(f"{fam}: {len(models)} models -> {out / f'class_vis_{fam}{args.tag}.png'}", flush=True)
    with open(out / f"class_vis{args.tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)


if __name__ == "__main__":
    main()
