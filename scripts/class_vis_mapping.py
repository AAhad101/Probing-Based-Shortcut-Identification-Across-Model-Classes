"""Can class visualisation predict a model's mapping? (post-hoc, dev seeds; openworld/class_vis.py)

    uv run python scripts/class_vis_mapping.py                         # seeds 0 1, all mappings, rho 0.95 0.99 0.998
    uv run python scripts/class_vis_mapping.py --variants robust --seeds 0 --limit 4    # quick look

Extension of the class-visualisation demo (scripts/class_visualisation.py) from a figure to a measurement.
For every differentiable zoo model: take one UNCOLOURED test digit per class (R = G = B, the first test
image of each class), push each one towards every class by gradient ascent (variant plain: L2 pull to the
start; robust: + jitter, blur, total variation), round to uint8, read the cue off each result (colour:
chroma vs the palette; lsb: bits vs the candidate bit-planes), average over the starts and decode:
  mapping   closest of the 4 zoo mappings (chance 0.25) — what the meta-classifier predicts
  per-class cue named for each class on its own (chance 0.20); perm. = best one-cue-per-class assignment
  all 5     every class right
The candidate cues are used only for this scoring. Colour lr/svm (HOG features) are not differentiable
and are skipped. Never the locked test seeds.
Outputs: <out>/models.csv, summary.md, examples_<family>.png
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

from shortcut_probe.data.build import DatasetBuilder
from shortcut_probe.data.config import PROJECT_ROOT
from shortcut_probe.learned import select_runs, to_diff
from shortcut_probe.openworld.class_vis import VisConfig, vis_similarity, visualise_classes
from shortcut_probe.openworld.readout import assign_cues, column_argmax, mapping_from_cues
from shortcut_probe.targets import load_target
from shortcut_probe.utils.device import default_device
from shortcut_probe.zoo.zoo import is_test_seed

KINDS = ("cnn", "mlp", "resnet_linear", "lr", "svm")
VARIANTS = {"plain": VisConfig(), "robust": VisConfig(robust=True, tv=0.003)}  # the demo's two settings
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def grey_starts(builder: DatasetBuilder, index: int = 0) -> np.ndarray:
    """The `index`-th test digit of every class, as uint8 [C, 28, 28, 3] with R = G = B (no cue)."""
    base = builder.base_for("test_a")  # the MNIST test images (uncoloured)
    idx = [np.flatnonzero(base.labels == c)[index] for c in range(builder.cfg.num_classes)]
    return np.repeat(base.images[idx][..., None], 3, axis=-1)


def fmt(v) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


def run(args) -> None:
    if any(is_test_seed(s) for s in args.seeds):
        raise SystemExit(f"seeds {args.seeds} include locked test seeds: dev seeds only")
    builder = DatasetBuilder()
    mappings = np.asarray(builder.mappings)
    C = builder.cfg.num_classes
    starts = grey_starts(builder)
    device = torch.device(args.device) if args.device else default_device()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, examples, t0 = [], {}, time.perf_counter()
    for family in args.families:
        runs = select_runs(args.zoo, family, args.seeds, kinds=args.kinds, rhos=args.rhos)[: args.limit or None]
        print(f"{family}: {len(runs)} models on {device}", flush=True)
        for i, run_dir in enumerate(runs):
            rec = json.loads((run_dir / "metrics.json").read_text())
            s = rec["spec"]
            model = to_diff(load_target(run_dir / "model", device=device), device)
            if model is None:
                continue
            true = mappings[int(s["mapping_id"])]
            for vname in args.variants:
                t = time.perf_counter()
                res = visualise_classes(model, starts, C, VARIANTS[vname], device)
                sim = vis_similarity(res, family, builder.palette, builder.lsb_patterns)
                pred, perm = column_argmax(sim), assign_cues(sim)
                rows.append({"family": family, "variant": vname, "id": rec["id"], "kind": s["kind"],
                             "mapping_id": int(s["mapping_id"]), "rho": float(s["rho"]), "seed": int(s["seed"]),
                             "reliance": float(rec["metrics"]["reliance"]),
                             "true_cues": "".join(map(str, true)), "pred_cues": "".join(map(str, pred)),
                             "mapping_pred": int(mapping_from_cues(sim[None], mappings)[0]),
                             "mapping_ok": float(mapping_from_cues(sim[None], mappings)[0] == int(s["mapping_id"])),
                             "class_acc": float((pred == true).mean()), "perm_acc": float((perm == true).mean()),
                             "all5": float((pred == true).all()), "sim_true": float(sim[true, np.arange(C)].mean()),
                             "p_uint8": float(res["p_uint8"].mean()), "change": float(res["change"].mean()),
                             "seconds": time.perf_counter() - t})
                key = (family, vname, s["kind"])
                if key not in examples and float(s["rho"]) == max(args.rhos):
                    examples[key] = (res["images"][:, 0], true, rec["id"])
            if (i + 1) % 10 == 0 or i + 1 == len(runs):
                print(f"  {i + 1}/{len(runs)} ({(time.perf_counter() - t0) / 60:.1f} min); last {rec['id']}: "
                      + ", ".join(f"{r['variant']} mapping {'ok' if r['mapping_ok'] else 'wrong'} "
                                  f"{int(r['class_acc'] * C)}/{C}" for r in rows[-len(args.variants):]), flush=True)
    with open(out / "models.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    (out / "config.json").write_text(json.dumps({**vars(args), "variants_cfg": {k: vars(v) for k, v in VARIANTS.items()},
                                                 "starts": "first test digit of each class, grey"}, indent=1))
    summarise(rows, args, out)
    for family in args.families:
        _figure(examples, family, args, builder, out)


def summarise(rows: list[dict], args, out: Path) -> None:
    cols = [("mapping_ok", "mapping (chance 0.25)"), ("class_acc", "per-class (0.20)"), ("perm_acc", "perm."),
            ("all5", "all 5"), ("p_uint8", "p(target)"), ("change", "mean |change|")]

    def line(label, rs):
        return f"| {label} | {len(rs)} | " + " | ".join(fmt(float(np.mean([r[c] for r in rs]))) for c, _ in cols) + " |"

    lines = ["# Class visualisation as a mapping predictor (post-hoc, dev seeds)", "",
             f"Seeds {args.seeds}, ρ {args.rhos}, all 4 mappings. Every differentiable model; one grey test digit per "
             "class is pushed towards each class (200 Adam steps, lr 0.01, L2 0.05 to the start; robust = + jitter "
             "≤ 2 px, blur every 10 steps, TV 0.003 — the class_visualisation.py demo settings). The cue is read off "
             "the rounded uint8 results (colour: brightness-weighted chroma, cosine with the palette; lsb: share of "
             "LSBs equal to each candidate bit-plane) and averaged over the 5 starts. **mapping** = closest of the 4 "
             "zoo mappings; **per-class** = each class's best cue on its own; **perm.** = best one-cue-per-class "
             "assignment; **all 5** = every class right. p(target) = model probability of the target class on the "
             "rounded image; change = mean |x − start| (0–1 scale).", ""]
    head = "| {} | models | " + " | ".join(c[1] for c in cols) + " |"
    sep = "|---|---|" + "---|" * len(cols)
    for family in args.families:
        fr = [r for r in rows if r["family"] == family]
        if not fr:
            continue
        lines += [f"## {family}", ""]
        for vname in args.variants:
            vr = [r for r in fr if r["variant"] == vname]
            lines += [f"### {vname}", "", head.format("kind"), sep]
            for k in KINDS:
                kr = [r for r in vr if r["kind"] == k]
                if kr:
                    lines.append(line(k, kr))
            lines += [line("all", vr), "", head.format("ρ"), sep]
            for rho in sorted({r["rho"] for r in vr}):
                lines.append(line(f"{rho:g}", [r for r in vr if r["rho"] == rho]))
            lines += [""]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def _figure(examples: dict, family: str, args, builder: DatasetBuilder, out: Path) -> None:
    keys = [k for k in examples if k[0] == family]
    if not keys:
        return
    keys.sort(key=lambda k: (args.variants.index(k[1]), KINDS.index(k[2])))
    C = builder.cfg.num_classes
    fig, axes = plt.subplots(len(keys), C, figsize=(1.3 * C + 1.2, 1.4 * len(keys) + 0.8), facecolor=SURFACE, squeeze=False)
    for r, key in enumerate(keys):
        imgs, true, rid = examples[key]
        for c in range(C):
            ax = axes[r, c]
            ax.imshow(imgs[c] if family == "colour" else (imgs[c] & 1) * 255)
            ax.set_xticks([]), ax.set_yticks([])
            if family == "colour":
                ax.add_patch(plt.Rectangle((22, 0), 6, 4, color=builder.palette[true[c]] / 255.0, ec="white", lw=0.5))
            if r == 0:
                ax.set_title(f"→ class {c}", fontsize=7, color=INK)
        axes[r, 0].set_ylabel(f"{key[1]}\n{key[2].replace('resnet_linear', 'resnet')}", fontsize=7, color=INK)
    what = "swatch = the true cue colour of that class" if family == "colour" else "shown: least-significant bits"
    fig.suptitle(f"{family}: first grey test digit pushed towards each class (seed {args.seeds[0]}, ρ {max(args.rhos):g}); "
                 f"{what}", fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(out / f"examples_{family}.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zoo", default=str(PROJECT_ROOT / "artifacts" / "zoo"))
    p.add_argument("--families", nargs="*", default=["colour", "lsb"])
    p.add_argument("--kinds", nargs="*", default=None)
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1])
    p.add_argument("--rhos", type=float, nargs="*", default=[0.95, 0.99, 0.998])
    p.add_argument("--variants", nargs="*", default=["plain", "robust"], choices=list(VARIANTS))
    p.add_argument("--device", default=None)
    p.add_argument("--limit", type=int, default=None, help="at most this many models per family")
    p.add_argument("--out", default=str(PROJECT_ROOT / "results" / "openworld" / "class_vis"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
