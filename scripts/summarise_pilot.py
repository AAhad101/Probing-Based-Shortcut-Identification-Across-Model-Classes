"""Summarise pilot runs into tables and plots under results/.

    uv run python scripts/summarise_pilot.py --stage 1
    uv run python scripts/summarise_pilot.py --stage 2

Reads every <runs>/<id>/metrics.json (default runs dir: artifacts/pilot/stage<N>) and
writes results/pilot_stage<N>/:
  runs.csv       one row per model (spec, hparams summary, metrics, times)
  summary.md     per-(family, target) tables (mean ± std over the models in each cell) and timings
  stage 2 also:  reliance_vs_rho.png, acc_vs_rho.png, cue_follow_vs_rho.png, and
                 reliance_vs_rho_zoom.png (rho >= 0.8 on a log scale of 1 - rho)
runs.csv includes every hyperparameter as an hp_<name> column.
The timing table includes a rough full-zoo estimate (960 models per target).
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ZOO_MODELS_PER_TARGET = 960  # 2 families x 4 mappings x 6 rho (5 + extra 1.0) x 20 seeds


def load_records(runs_dir: Path) -> list[dict]:
    recs = []
    for path in sorted(runs_dir.glob("*/metrics.json")):
        recs.append(json.loads(path.read_text()))
    return recs


def variant(rec: dict) -> str:
    tag = rec["spec"].get("tag", "")
    return f"{rec['spec']['kind']}[{tag}]" if tag else rec["spec"]["kind"]


def mean_std(values) -> str:
    v = np.array([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if v.size == 0:
        return "–"
    return f"{v.mean():.3f} ± {v.std():.3f}" if v.size > 1 else f"{v.mean():.3f}"


def write_csv(recs: list[dict], path: Path) -> None:
    metric_keys = sorted({k for r in recs for k, v in r["metrics"].items() if not isinstance(v, list)})
    hp_keys = sorted({k for r in recs for k in r.get("hparams", {})})
    cols = ["id", "family", "kind", "tag", "mapping_id", "rho", "seed", "cue_only", "num_params",
            "epochs", "best_val_acc", "fit_s", "total_s", "device"] + metric_keys + [f"hp_{k}" for k in hp_keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in recs:
            s = r["spec"]
            row = {"id": r["id"], "family": s["family"], "kind": s["kind"], "tag": s.get("tag", ""),
                   "mapping_id": s["mapping_id"], "rho": s["rho"], "seed": s["seed"], "cue_only": s["cue_only"],
                   "num_params": r["num_params"], "epochs": r["train"].get("epochs", ""),
                   "best_val_acc": r["train"].get("best_val_acc", ""), "fit_s": round(r["time_s"]["fit"], 2),
                   "total_s": round(r["time_s"]["total"], 2), "device": r.get("device", "")}
            row.update({k: r["metrics"].get(k, "") for k in metric_keys})
            row.update({f"hp_{k}": r.get("hparams", {}).get(k, "") for k in hp_keys})
            w.writerow(row)


def timing_table(recs: list[dict]) -> list[str]:
    by_kind = defaultdict(list)
    for r in recs:
        by_kind[(r["spec"]["kind"], r.get("device", ""))].append(r["time_s"]["total"])
    lines = ["## Timing", "", f"| Target | Device | Models | Mean s / model | Max s | Full zoo ({ZOO_MODELS_PER_TARGET} models), worker-hours |",
             "|---|---|---|---|---|---|"]
    for (kind, dev), ts in sorted(by_kind.items()):
        t = np.array(ts)
        lines.append(f"| {kind} | {dev} | {len(t)} | {t.mean():.1f} | {t.max():.1f} | "
                     f"{t.mean() * ZOO_MODELS_PER_TARGET / 3600:.1f} |")
    lines += ["", "Divide worker-hours by the number of parallel workers for wall-clock time. "
              "ResNet/HOG times exclude the one-off feature precomputation.", ""]
    return lines


def stage1_summary(recs: list[dict]) -> list[str]:
    groups = defaultdict(list)
    for r in recs:
        groups[(r["spec"]["family"], variant(r))].append(r["metrics"])
    lines = ["# Pilot Stage 1 — cue-only learnability", "",
             "Labels depend only on the cue (chance 0.2). *Cue removed*: LSB zeroed / plain white digit "
             "(should fall to ~0.2). *Follows swapped cue*: same images with the next cue (should be ~1).", "",
             "| Family | Target | Seeds | Cue-only acc | Cue removed | Follows swapped cue |", "|---|---|---|---|---|---|"]
    for (family, var), ms in sorted(groups.items()):
        lines.append(f"| {family} | {var} | {len(ms)} | {mean_std(m['cue_only_acc'] for m in ms)} | "
                     f"{mean_std(m['cue_removed_acc'] for m in ms)} | {mean_std(m['follows_swapped_cue'] for m in ms)} |")
    return lines + [""]


def stage2_summary(recs: list[dict], out_dir: Path, title: str = "Pilot Stage 2 — reliance vs rho") -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = defaultdict(lambda: defaultdict(list))  # (family, kind) -> rho -> [metrics]
    for r in recs:
        data[(r["spec"]["family"], variant(r))][r["spec"]["rho"]].append(r["metrics"])
    families = sorted({f for f, _ in data})
    lines = [f"# {title}", "",
             "reliance = acc A − acc B. Mean ± std over all models in each cell "
             "(pilot: one model per seed, each seed with its own mapping; zoo: every seed × every mapping).", ""]
    for family in families:
        kinds = sorted(k for f, k in data if f == family)
        rhos = sorted({rho for k in kinds for rho in data[(family, k)]})
        lines += [f"## {family}: reliance", "", "| Target | " + " | ".join(f"ρ={r:g}" for r in rhos) + " |",
                  "|---|" + "---|" * len(rhos)]
        for k in kinds:
            cells = [mean_std(m["reliance"] for m in data[(family, k)].get(rho, [])) for rho in rhos]
            lines.append(f"| {k} | " + " | ".join(cells) + " |")
        lines += ["", f"## {family}: acc A / acc B / cue-follow C (means)", "",
                  "| Target | " + " | ".join(f"ρ={r:g}" for r in rhos) + " |", "|---|" + "---|" * len(rhos)]
        for k in kinds:
            cells = []
            for rho in rhos:
                ms = data[(family, k)].get(rho, [])
                cells.append("–" if not ms else
                             f"{np.mean([m['acc_a'] for m in ms]):.2f} / {np.mean([m['acc_b'] for m in ms]):.2f} / "
                             f"{np.mean([m['cue_follow_c'] for m in ms]):.2f}")
            lines.append(f"| {k} | " + " | ".join(cells) + " |")
        lines.append("")

    for metric, fname, ylabel in [("reliance", "reliance_vs_rho.png", "reliance (acc A − acc B)"),
                                  ("acc_b", "acc_vs_rho.png", "acc B (cue balanced)"),
                                  ("cue_follow_c", "cue_follow_vs_rho.png", "cue-follow rate on TEST-C")]:
        fig, axes = plt.subplots(1, len(families), figsize=(6 * len(families), 4.5), squeeze=False)
        for ax, family in zip(axes[0], families):
            for k in sorted(k for f, k in data if f == family):
                rhos = sorted(data[(family, k)])
                vals = [[m[metric] for m in data[(family, k)][r]] for r in rhos]
                ax.errorbar(rhos, [np.mean(v) for v in vals], yerr=[np.std(v) for v in vals],
                            marker="o", capsize=3, label=k)
            ax.set_title(family)
            ax.set_xlabel("ρ (train/test-A cue correlation)")
            ax.set_ylabel(ylabel)
            ax.axvline(0.2, color="grey", lw=0.8, ls=":")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=120)
        plt.close(fig)
        lines.append(f"![{metric}]({fname})")

    # Zoom on the high-rho region: x = 1 - rho on a log scale (rho = 1 drawn at 1e-4).
    fig, axes = plt.subplots(1, len(families), figsize=(6 * len(families), 4.5), squeeze=False)
    for ax, family in zip(axes[0], families):
        ticks = set()
        for k in sorted(k for f, k in data if f == family):
            rhos = [r for r in sorted(data[(family, k)]) if r >= 0.8]
            xs = [max(1 - r, 1e-4) for r in rhos]
            vals = [[m["reliance"] for m in data[(family, k)][r]] for r in rhos]
            ax.errorbar(xs, [np.mean(v) for v in vals], yerr=[np.std(v) for v in vals],
                        marker="o", capsize=3, label=k)
            ticks.update(zip(xs, rhos))
        ax.set_xscale("log")
        ax.invert_xaxis()
        ticks = sorted(ticks, reverse=True)
        ax.set_xticks([x for x, _ in ticks])
        ax.set_xticklabels([f"{r:g}" for _, r in ticks], rotation=45)
        ax.minorticks_off()
        ax.set_title(f"{family} (high ρ, log scale of 1 − ρ)")
        ax.set_xlabel("ρ")
        ax.set_ylabel("reliance (acc A − acc B)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "reliance_vs_rho_zoom.png", dpi=120)
    plt.close(fig)
    lines.append("![reliance zoom](reliance_vs_rho_zoom.png)")
    return lines + [""]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", type=int, choices=[1, 2], required=True)
    p.add_argument("--runs", default=None, help="default: artifacts/pilot/stage<N>")
    p.add_argument("--out", default=None, help="default: results/pilot_stage<N>")
    p.add_argument("--title", default=None, help="stage 2 summary title (e.g. for zoo runs)")
    args = p.parse_args()

    runs_dir = Path(args.runs or f"artifacts/pilot/stage{args.stage}")
    out_dir = Path(args.out or f"results/pilot_stage{args.stage}")
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = load_records(runs_dir)
    if not recs:
        raise SystemExit(f"no metrics.json found under {runs_dir}")
    failed = sorted(p.parent.name for p in runs_dir.glob("*/error.txt") if not (p.parent / "metrics.json").exists())

    write_csv(recs, out_dir / "runs.csv")
    if args.stage == 1:
        lines = stage1_summary(recs)
    else:
        lines = stage2_summary(recs, out_dir, args.title) if args.title else stage2_summary(recs, out_dir)
    lines += timing_table(recs)
    lines += [f"{len(recs)} models summarised from `{runs_dir}`."]
    if failed:
        lines += ["", f"**{len(failed)} failed runs** (see error.txt): " + ", ".join(failed)]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten to {out_dir}")


if __name__ == "__main__":
    main()
