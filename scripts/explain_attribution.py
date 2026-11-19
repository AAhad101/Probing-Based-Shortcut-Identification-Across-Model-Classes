"""Idea 1: which probes and class outputs the meta-classifiers use (post-hoc, dev seeds only).

    .venv/bin/python scripts/explain_attribution.py                                  # MNIST, tier 0
    .venv/bin/python scripts/explain_attribution.py --probe-groups tier0 tier1 tier2
    SP_DATASET=cifar .venv/bin/python scripts/explain_attribution.py --cache artifacts/cifar_detector \
        --hparams results/cifar/final/chosen_hparams.json --out results/cifar/explain/attribution

Reads the descriptor cache of detect.py (fill it first with detect.py --descriptors-only) and the
heads' fixed hyperparameters (chosen_hparams.json). Dev seeds, main rho grid; the locked test
seeds are dropped. Per family and probe group:

  gradient x input   lr / mlp / mtl fitted on all dev models; for every dev model, the gradient of
                     the logit of its predicted mapping (and of the predicted reliance) times
                     (descriptor - mean). Summed |attribution| -> share per probe type, per class
                     output and per (probe type, model kind); mean maps [probe, class] per type.
  permutation        every head incl. rf, out-of-sample: 4 seed-grouped folds; each probe type's
                     columns (and each class output's columns) shuffled across the held-out models;
                     drop in mapping accuracy and in within-rho reliance Spearman.

Writes <out>/{shares.csv, permutation.csv, maps_<family>_<group>.npz, summary.md,
attribution_<family>_<group>.png, permutation_<family>_<group>.png}.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed

from shortcut_probe.detector import HEADS
from shortcut_probe.explain import (DIFFERENTIABLE_HEADS, fit_head, gradient_x_input, group_permutation_importance,
                                    summarise_attribution, to_torch, type_shares)
from shortcut_probe.probes import featurize, group_kinds, kinds_for, load_descriptors, load_groups
from shortcut_probe.utils.seeding import derive_rng
from shortcut_probe.zoo.zoo import EXTRA_RHOS, KINDS, is_test_seed

INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
HEAD_COLOURS = {"lr": "#2a78d6", "mlp": "#eb6834", "rf": "#3c9a5f", "mtl": "#8a5cc2"}
KEY_PERMUTATION = 60  # derive_rng key for the permutation shuffles (listed in CLAUDE.md)


def load_dev(cache: Path, family: str) -> tuple[dict, dict]:
    if not cache.exists():
        raise SystemExit(f"{family}: no descriptor cache at {cache}; run scripts/detect.py --descriptors-only first")
    logp, meta, info = load_descriptors(cache)
    if info.get("kinds") != kinds_for(family):
        raise SystemExit(f"{family}: {cache} has probe types {info.get('kinds')}, expected {kinds_for(family)}")
    dev = ~np.isin(meta["rho"], EXTRA_RHOS) & ~is_test_seed(meta["seed"])
    return {k: v[dev] for k, v in logp.items()}, {k: v[dev] for k, v in meta.items()}


def gradient_shares(x, meta, sizes, n_classes, head, hp) -> tuple[list[dict], dict]:
    """Rows of attribution shares and the mean |attribution| maps, for one differentiable head."""
    fitted = fit_head(head, hp, x, meta["mapping_id"].astype(int), meta["reliance"].astype(float))
    rows, maps = [], {}
    for task in ("mapping", "reliance"):
        attr = gradient_x_input(to_torch(fitted[task], head, task), x, task)
        maps[task] = summarise_attribution(attr, sizes, n_classes)
        for unit, v in type_shares(attr, sizes, n_classes).items():
            rows.append({"task": task, "unit": unit, "kind": "all", "share": v})
        cls = np.abs(attr).reshape(len(attr), -1, n_classes).sum(axis=(0, 1))
        for c, v in enumerate(cls / cls.sum()):
            rows.append({"task": task, "unit": f"class_{c}", "kind": "all", "share": float(v)})
        for k in KINDS:
            m = meta["kind"] == k
            if m.any():
                for unit, v in type_shares(attr[m], sizes, n_classes).items():
                    rows.append({"task": task, "unit": unit, "kind": k, "share": v})
    return [{"head": head, **r} for r in rows], maps


def permutation(x, meta, sizes, n_classes, head, hp, folds, repeats, rng) -> list[dict]:
    groups, start = {}, 0
    for name, k in sizes.items():
        groups[name] = np.arange(start, start + k * n_classes)
        start += k * n_classes
    for c in range(n_classes):
        groups[f"class_{c}"] = np.arange(c, x.shape[1], n_classes)
    res = group_permutation_importance(x, meta, groups, head, hp, n_folds=folds, n_repeats=repeats, rng=rng)
    rows = [{"head": head, "unit": "(none: baseline)", "mapping_acc": res["base"]["mapping_acc"],
             "reliance_within_rho": res["base"]["reliance_within_rho"]}]
    return rows + [{"head": head, "unit": g, **d} for g, d in res["drop"].items()]


def fig_maps(maps_by_head: dict, family: str, group: str, out: Path) -> None:
    heads = list(maps_by_head)
    types = list(next(iter(maps_by_head.values()))["mapping"])
    fig, axes = plt.subplots(len(heads), len(types), figsize=(2.6 * len(types), 1.3 * len(heads) + 0.8),
                             facecolor=SURFACE, squeeze=False)
    for a, h in enumerate(heads):
        vmax = max(m.max() for m in maps_by_head[h]["mapping"].values())
        for b, t in enumerate(types):
            ax = axes[a, b]
            ax.imshow(maps_by_head[h]["mapping"][t].T, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
            ax.set_xticks([]), ax.set_yticks(range(maps_by_head[h]["mapping"][t].shape[1]))
            ax.tick_params(labelsize=6)
            if a == 0:
                ax.set_title(t, fontsize=8, color=INK)
            if b == 0:
                ax.set_ylabel(f"{h}\nclass output", fontsize=7)
            if a == len(heads) - 1:
                ax.set_xlabel("probe", fontsize=7)
    fig.suptitle(f"{family}, {group}: mean |gradient × input| of the predicted-mapping logit, per probe (x) "
                 "and class output (y); one colour scale per head", fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_permutation(rows: list[dict], types: list[str], family: str, group: str, out: Path) -> None:
    heads = sorted({r["head"] for r in rows}, key=list(HEADS).index)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), facecolor=SURFACE)
    w = 0.8 / len(heads)
    for ax, metric, title in zip(axes, ("mapping_acc", "reliance_within_rho"),
                                 ("drop in mapping accuracy", "drop in within-ρ reliance Spearman")):
        for i, h in enumerate(heads):
            vals = [next(r[metric] for r in rows if r["head"] == h and r["unit"] == t) for t in types]
            ax.bar(np.arange(len(types)) + (i - (len(heads) - 1) / 2) * w, vals, w, color=HEAD_COLOURS[h], label=h)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(len(types)), types, fontsize=8, rotation=20)
        ax.set_title(title, fontsize=9, loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"{family}, {group}: shuffle one probe type across held-out models (4 seed-grouped folds)",
                 fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", default="artifacts/detector")
    p.add_argument("--hparams", default="results/final/chosen_hparams.json")
    p.add_argument("--groups", default="tiers")
    p.add_argument("--probe-groups", nargs="*", default=["tier0"], help="groups of --groups to explain")
    p.add_argument("--families", nargs="*", default=["colour", "lsb"])
    p.add_argument("--heads", nargs="*", default=list(HEADS), choices=list(HEADS))
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--probe-seed", type=int, default=0)
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--jobs", type=int, default=-1)
    p.add_argument("--out", default="results/explain/attribution")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = load_groups(args.groups)
    hparams = json.loads(Path(args.hparams).read_text())

    share_rows, perm_rows = [], []
    lines = ["# Descriptor attribution (idea 1, post-hoc)", "",
             f"Dev seeds only, main ρ grid. Heads use the fixed hyperparameters of {args.hparams}. "
             "Gradient × input: share of the summed |attribution| of the predicted-mapping logit (or the predicted "
             "reliance) per probe type, heads fitted on all dev models. Permutation: drop when one probe type is "
             f"shuffled across held-out models ({args.folds} seed-grouped folds, {args.repeats} shuffles).", ""]
    for fam in args.families:
        logp, meta = load_dev(Path(args.cache) / f"descriptors_{fam}_k{args.k}_s{args.probe_seed}.npz", fam)
        hp = hparams["families"][fam]
        n_classes = next(iter(logp.values())).shape[2]
        for gi, group in enumerate(args.probe_groups):
            types = group_kinds(spec["groups"][group], fam)
            if not types:
                continue
            x = np.concatenate([featurize(logp[t], "logp") for t in types], axis=1)
            sizes = {t: logp[t].shape[1] for t in types}
            print(f"{fam} {group}: {len(x)} dev models, {x.shape[1]} features", flush=True)
            dheads = [h for h in args.heads if h in DIFFERENTIABLE_HEADS]
            grads = Parallel(n_jobs=1 if args.jobs == 1 else max(1, min(len(dheads), 4)))(
                delayed(gradient_shares)(x, meta, sizes, n_classes, h, hp[h]) for h in dheads)
            maps_by_head = {}
            for h, (rows, maps) in zip(dheads, grads):
                share_rows += [{"family": fam, "group": group, **r} for r in rows]
                maps_by_head[h] = maps
            np.savez_compressed(out / f"maps_{fam}_{group}.npz", **{f"{h}__{task}__{t}": m
                                for h, mm in maps_by_head.items() for task, d in mm.items() for t, m in d.items()})
            perms = Parallel(n_jobs=args.jobs)(
                delayed(permutation)(x, meta, sizes, n_classes, h, hp[h], args.folds, args.repeats,
                                     derive_rng(0, KEY_PERMUTATION, gi, i, len(fam)))
                for i, h in enumerate(args.heads))
            fam_perm = [{"family": fam, "group": group, **r} for rows in perms for r in rows]
            perm_rows += fam_perm
            if maps_by_head:
                fig_maps(maps_by_head, fam, group, out / f"attribution_{fam}_{group}.png")
            fig_permutation(fam_perm, types, fam, group, out / f"permutation_{fam}_{group}.png")

            lines += [f"## {fam}, {group} ({len(x)} dev models)", "",
                      "Gradient × input share of the mapping decision (all kinds):", "",
                      "| probe type | " + " | ".join(dheads) + " |", "|---|" + "---|" * len(dheads)]
            for t in types:
                lines.append(f"| {t} | " + " | ".join(
                    f"{next(r['share'] for r in share_rows if r['family'] == fam and r['group'] == group and r['head'] == h and r['task'] == 'mapping' and r['unit'] == t and r['kind'] == 'all'):.2f}"
                    for h in dheads) + " |")
            lines += ["", "Permutation drop (mapping accuracy / within-ρ reliance); baseline first:", "",
                      "| unit | " + " | ".join(args.heads) + " |", "|---|" + "---|" * len(args.heads)]
            for u in ["(none: baseline)"] + types + [f"class_{c}" for c in range(n_classes)]:
                cells = [next((f"{r['mapping_acc']:.2f} / {r['reliance_within_rho']:.2f}" for r in fam_perm
                               if r["head"] == h and r["unit"] == u), "–") for h in args.heads]
                lines.append(f"| {u} | " + " | ".join(cells) + " |")
            lines.append("")
    for name, rows in (("shares.csv", share_rows), ("permutation.csv", perm_rows)):
        if rows:
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
