"""Stage 3 / mini detector: probe every zoo model, then predict its mapping and reliance.

    .venv/bin/python scripts/detect.py --runs artifacts/zoo --out results/stage3

1. Descriptors: every saved model under --runs is fed the fixed probe sets (noise, mnist,
   cued; k each) and its log-probabilities are cached per family in
   artifacts/detector/descriptors_<family>_k<k>_s<seed>.npz (incremental: only models not
   yet in the cache are probed, so re-running after more seeds finish is cheap).
2. Detectors, per family, with leave-one-seed-out cross-validation:
     probe sets  noise | mnist | cued | agnostic (noise + mnist) | all
     variants    logp | centred | entropy (control)
     heads       lr (logistic / ridge) | mlp
   on the main rho grid (rho = 1.0 excluded), plus the LR head with rho = 1.0 included.
   Detector hyperparameters (LR C, ridge alpha, MLP weight decay + hidden size) are tuned
   inside each training fold by leave-one-seed-out; the chosen values are in results.json.
3. Writes <out>/results.csv (one row per setting), <out>/results.json (incl. breakdowns by
   rho and target kind), <out>/summary.md, reliance scatter plots and the headline
   setting's out-of-fold predictions.

Headline setting: cue-agnostic probes (noise + mnist), logp, LR. "cued" probes use
knowledge of the cue type and are a reference, not the baseline.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from shortcut_probe.data import DatasetBuilder
from shortcut_probe.detector import HEADS, evaluate_detector
from shortcut_probe.probes import (PROBE_KINDS, VARIANTS, extract_descriptors, featurize, find_runs,
                                   load_descriptors, make_probe_sets, save_descriptors)
from shortcut_probe.zoo.zoo import EXTRA_RHOS

PROBE_GROUPS = {"noise": ["noise"], "mnist": ["mnist"], "cued": ["cued"], "agnostic": ["noise", "mnist"],
                "all": list(PROBE_KINDS)}
HEADLINE = ("agnostic", "logp", "lr")


def descriptors_for_family(family: str, runs_root: Path, cache: Path, k: int, probe_seed: int,
                           builder: DatasetBuilder) -> tuple[dict, dict]:
    runs = [r for r in find_runs(runs_root) if r.name.startswith(f"{family}_")]
    if not runs:
        raise SystemExit(f"no saved {family} models under {runs_root}")
    logp, meta = {}, {}
    if cache.exists():
        logp, meta, info = load_descriptors(cache)
        if info.get("k") != k or info.get("probe_seed") != probe_seed:
            logp, meta = {}, {}
    known = set(meta.get("id", []))
    todo = [r for r in runs if r.name not in known]
    print(f"{family}: {len(runs)} models, {len(known)} cached descriptors, {len(todo)} to probe", flush=True)
    if todo:
        probes = make_probe_sets(family, k, builder, probe_seed)
        new_logp, new_meta = extract_descriptors(todo, probes)
        if meta:
            logp = {kk: np.concatenate([logp[kk], new_logp[kk]]) for kk in new_logp}
            meta = {kk: np.concatenate([meta[kk], new_meta[kk]]) for kk in new_meta}
        else:
            logp, meta = new_logp, new_meta
        save_descriptors(cache, logp, meta, {"k": k, "probe_seed": probe_seed, "kinds": list(probes)})
    keep = np.isin(meta["id"], [r.name for r in runs])  # ignore cached models that were deleted
    return {kk: v[keep] for kk, v in logp.items()}, {kk: v[keep] for kk, v in meta.items()}


def subset(logp: dict, meta: dict, mask: np.ndarray) -> tuple[dict, dict]:
    return {k: v[mask] for k, v in logp.items()}, {k: v[mask] for k, v in meta.items()}


def run_settings(family: str, logp: dict, meta: dict, heads, rho_set: str, n_jobs=None) -> list[dict]:
    rows = []
    for group, kinds in PROBE_GROUPS.items():
        for variant in VARIANTS:
            x = np.concatenate([featurize(logp[kind], variant) for kind in kinds], axis=1)
            for head in heads:
                res = evaluate_detector(x, meta, head, n_jobs=n_jobs)
                rows.append({"family": family, "rho_set": rho_set, "probes": group, "variant": variant,
                             "head": head, "result": res})
                m, r = res["mapping"], res["reliance"]
                print(f"  {family:6} {rho_set:9} {group:8} {variant:8} {head:3}  mapping acc {m['acc']:.3f}  "
                      f"reliance spearman {r['spearman']:.3f} (within-rho {r['spearman_within_rho']:.3f}) "
                      f"R2 {r['r2']:.3f}", flush=True)
    return rows


def fmt(v: float) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def write_outputs(rows: list[dict], metas: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cols = ["family", "rho_set", "probes", "variant", "head", "n_models", "n_features", "mapping_acc",
            "reliance_spearman", "reliance_spearman_within_rho", "reliance_r2", "reliance_mae", "reliance_pearson"]
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for row in rows:
            res = row["result"]
            w.writerow([row["family"], row["rho_set"], row["probes"], row["variant"], row["head"], res["n_models"],
                        res["n_features"], res["mapping"]["acc"], res["reliance"]["spearman"],
                        res["reliance"]["spearman_within_rho"], res["reliance"]["r2"], res["reliance"]["mae"],
                        res["reliance"]["pearson"]])
    slim = [{**{k: v for k, v in row.items() if k != "result"},
             **{k: v for k, v in row["result"].items() if k != "predictions"}} for row in rows]
    (out / "results.json").write_text(json.dumps(slim, indent=1))

    lines = ["# Stage 3 — mini detector", "",
             "Leave-one-seed-out CV (test folds only contain unseen architectures). Mapping chance = 0.25. "
             "Reliance = acc A − acc B. *Within-ρ* = mean Spearman inside each ρ level (does the detector "
             "rank models beyond just recovering ρ?). Headline: cue-agnostic probes (noise + mnist), logp, LR.", ""]
    for family in sorted({r["family"] for r in rows}):
        fam = [r for r in rows if r["family"] == family and r["rho_set"] == "grid"]
        n = fam[0]["result"]["n_models"]
        lines += [f"## {family} — main ρ grid ({n} models)", "",
                  "| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in fam:
            m, rel = r["result"]["mapping"], r["result"]["reliance"]
            star = " ⭐" if (r["probes"], r["variant"], r["head"]) == HEADLINE else ""
            lines.append(f"| {r['probes']}{star} | {r['variant']} | {r['head']} | {fmt(m['acc'])} | "
                         f"{fmt(rel['spearman'])} | {fmt(rel['spearman_within_rho'])} | {fmt(rel['r2'])} | "
                         f"{fmt(rel['mae'])} |")
        head = next((r for r in fam if (r["probes"], r["variant"], r["head"]) == HEADLINE), None)
        if head:
            m, rel = head["result"]["mapping"], head["result"]["reliance"]
            lines += ["", f"### {family} — headline setting by target and by ρ", "",
                      "| Target | Mapping acc | Reliance Spearman |", "|---|---|---|"]
            for kind in m["acc_by_kind"]:
                lines.append(f"| {kind} | {fmt(m['acc_by_kind'][kind])} | {fmt(rel['spearman_by_kind'].get(kind))} |")
            lines += ["", "| ρ | Mapping acc | Reliance Spearman |", "|---|---|---|"]
            for rho in m["acc_by_rho"]:
                lines.append(f"| {rho} | {fmt(m['acc_by_rho'][rho])} | {fmt(rel['spearman_by_rho'].get(rho))} |")
        extra = [r for r in rows if r["family"] == family and r["rho_set"] == "with_1.0"]
        if extra:
            lines += ["", f"### {family} — ρ = 1.0 included (LR head, extra analysis)", "",
                      "| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |",
                      "|---|---|---|---|---|---|"]
            for r in extra:
                m, rel = r["result"]["mapping"], r["result"]["reliance"]
                lines.append(f"| {r['probes']} | {r['variant']} | {fmt(m['acc'])} | "
                             f"{fmt(m['acc_by_rho'].get('1.0'))} | {fmt(rel['spearman'])} | {fmt(rel['r2'])} |")
        lines.append("")

    # Reliance scatter + out-of-fold predictions for the headline setting.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    heads = [r for r in rows if r["rho_set"] == "grid" and (r["probes"], r["variant"], r["head"]) == HEADLINE]
    if heads:
        fig, axes = plt.subplots(1, len(heads), figsize=(5.5 * len(heads), 5), squeeze=False)
        for ax, r in zip(axes[0], heads):
            meta = metas[(r["family"], "grid")]
            pred = r["result"]["predictions"]
            for kind in np.unique(meta["kind"]):
                sel = meta["kind"] == kind
                ax.scatter(meta["reliance"][sel], pred["reliance"][sel], s=10, alpha=0.6, label=kind)
            ax.plot([0, 0.8], [0, 0.8], color="grey", lw=0.8, ls="--")
            ax.set_xlabel("true reliance")
            ax.set_ylabel("predicted reliance (out-of-fold)")
            ax.set_title(f"{r['family']}: Spearman {r['result']['reliance']['spearman']:.2f}, "
                         f"mapping acc {r['result']['mapping']['acc']:.2f}")
            ax.legend(fontsize=8)
            with open(out / f"predictions_{r['family']}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "kind", "rho", "seed", "mapping_true", "mapping_pred", "reliance_true",
                            "reliance_pred"])
                for i in range(len(meta["id"])):
                    w.writerow([meta["id"][i], meta["kind"][i], meta["rho"][i], meta["seed"][i],
                                meta["mapping_id"][i], pred["mapping"][i], f"{meta['reliance'][i]:.4f}",
                                f"{pred['reliance'][i]:.4f}"])
        fig.tight_layout()
        fig.savefig(out / "reliance_scatter.png", dpi=120)
        plt.close(fig)
        lines += ["![reliance scatter](reliance_scatter.png)", ""]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="artifacts/zoo")
    p.add_argument("--out", default="results/stage3")
    p.add_argument("--cache", default="artifacts/detector", help="descriptor cache directory")
    p.add_argument("--k", type=int, default=64, help="probes per probe kind")
    p.add_argument("--probe-seed", type=int, default=0)
    p.add_argument("--families", nargs="*", default=["colour", "lsb"])
    p.add_argument("--heads", nargs="*", default=list(HEADS))
    p.add_argument("--no-extra", action="store_true", help="skip the rho = 1.0 analysis")
    p.add_argument("--jobs", type=int, default=-1, help="parallel jobs for the MLP grid search (-1 = all CPUs)")
    args = p.parse_args()

    builder = DatasetBuilder()
    rows, metas = [], {}
    for family in args.families:
        cache = Path(args.cache) / f"descriptors_{family}_k{args.k}_s{args.probe_seed}.npz"
        logp, meta = descriptors_for_family(family, Path(args.runs), cache, args.k, args.probe_seed, builder)
        grid = ~np.isin(meta["rho"], EXTRA_RHOS)
        lg, mg = subset(logp, meta, grid)
        metas[(family, "grid")] = mg
        rows += run_settings(family, lg, mg, args.heads, "grid", args.jobs)
        if not args.no_extra and (~grid).any():
            rows += run_settings(family, logp, meta, ["lr"], "with_1.0", args.jobs)
    write_outputs(rows, metas, Path(args.out))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
