"""Collect every learned-probe run into one summary (results/learned/SUMMARY_<eval>.md).

    .venv/bin/python scripts/summarise_learned.py                  # eval_s16-19 (validation seeds)
    .venv/bin/python scripts/summarise_learned.py --eval eval_s20-23

Reads <run>/config.json and <run>/<eval>/results.json for every run folder under results/learned
(pilots with "limit" in the name are skipped). Tables: main runs (k = 64, probe-init seeds 0-2,
mean +- sd over seeds) against random probe sets at the same k; the entropy control; the
ablations (no quantisation, k = 16 / 128) against random_mix at their own k; per target kind.
"""

import argparse
import json
from pathlib import Path

import numpy as np

HEADS = ("lr", "mlp", "rf", "mtl")
KINDS = ("cnn", "mlp", "resnet_linear", "lr", "svm")
METRICS = (("mapping", "mapping acc", lambda r: r["mapping"]["acc"]),
           ("rel", "reliance ρ", lambda r: r["reliance"]["spearman"]),
           ("within", "within-ρ", lambda r: r["reliance"]["spearman_within_rho"]))


def parse_name(name: str) -> dict:
    parts = name.split("_")
    i = next(j for j, t in enumerate(parts) if j > 1 and t[0] == "k" and t[1:].isdigit())  # variants may hold "_"
    return {"family": parts[0], "variant": "_".join(parts[1:i]), "k": int(parts[i][1:]),
            "tag": "_".join(parts[i + 1:]) or "main"}


def load(root: Path, ev: str) -> dict:
    runs = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and "limit" not in p.name):
        f = d / ev / "results.json"
        if f.exists():
            runs[d.name] = {**parse_name(d.name), "config": json.loads((d / "config.json").read_text()),
                            "rows": json.loads(f.read_text())}
    return runs


def pick(run: dict, probes: str, variant: str, head: str) -> dict | None:
    for r in run["rows"]:
        if r["probes"] == probes and r["variant"] == variant and r["head"] == head:
            return r
    return None


def fmt(values: list[float]) -> str:
    v = np.asarray(values, float)
    return "-" if v.size == 0 else (f"{v[0]:.3f}" if v.size == 1 else f"{v.mean():.3f} ± {v.std(ddof=1):.3f}")


def main_table(runs: dict, family: str, variant: str) -> list[str]:
    group = [r for r in runs.values() if r["family"] == family and r["variant"] == variant and r["k"] == 64
             and r["tag"] in ("main", "seed1", "seed2")]
    base = next((r for r in group if r["tag"] == "main"), None)
    if not group or base is None:
        return []
    randoms = sorted({r["probes"] for r in base["rows"] if r["probes"].startswith("random_") and r["probes"] != "random_mix"})
    lines = [f"**{family} / {variant}** — k = 64, {len(group)} probe-init seed(s); random sets are identical across seeds",
             "", "| head | metric | learned | random_mix | best random type | learned, entropy control |",
             "|---|---|---|---|---|---|"]
    for head in HEADS:
        for _, label, get in METRICS:
            learned = [get(x) for g in group if (x := pick(g, "learned", "logp", head))]
            entropy = [get(x) for g in group if (x := pick(g, "learned", "entropy", head))]
            mix = pick(base, "random_mix", "logp", head)
            best = max(((get(x), p) for p in randoms if (x := pick(base, p, "logp", head))), default=None)
            lines.append(f"| {head} | {label} | {fmt(learned)} | {fmt([get(mix)]) if mix else '-'} | "
                         f"{f'{best[0]:.3f} ({best[1][7:]})' if best else '-'} | {fmt(entropy)} |")
    return lines + [""]


def ablation_table(runs: dict) -> list[str]:
    lines = ["| family / variant | run | head | learned mapping | random_mix mapping | learned rel. ρ | random_mix rel. ρ |",
             "|---|---|---|---|---|---|---|"]
    order = {"main": 0, "noquant": 1}
    sel = sorted((n for n, r in runs.items() if r["tag"] in ("main", "noquant")),
                 key=lambda n: (runs[n]["family"], runs[n]["variant"], runs[n]["k"], order.get(runs[n]["tag"], 2)))
    for name in sel:
        r = runs[name]
        for head in ("mlp", "rf"):
            le, mx = pick(r, "learned", "logp", head), pick(r, "random_mix", "logp", head)
            if le and mx:
                lines.append(f"| {r['family']} / {r['variant']} | k={r['k']} {r['tag']} | {head} | "
                             f"{le['mapping']['acc']:.3f} | {mx['mapping']['acc']:.3f} | "
                             f"{le['reliance']['spearman']:.3f} | {mx['reliance']['spearman']:.3f} |")
    return lines + [""]


def paper_table(runs: dict) -> list[str]:
    """Our generator vs the paper's generator / reader (configs/learned_runs/probegen.txt), k = 64."""
    setups = (("ours: generator + 1-layer reader", "generator", ("main", "seed1", "seed2")),
              ("paper: probegen + 6-layer reader", "probegen", ("paper", "paper_seed1", "paper_seed2")),
              ("paper generator + 1-layer reader", "probegen", ("main",)),
              ("our generator + 6-layer reader", "generator", ("paperhead",)),
              ("paper: probegen + 6-layer reader, no early stop", "probegen", ("paper_nostop",)),
              ("paper: probegen + 6-layer reader, no early stop, no wd", "probegen", ("paper_nostop_nowd",)),
              ("our generator + 6-layer reader, no early stop", "generator", ("paperhead_nostop",)),
              ("our generator + 6-layer reader, no early stop, no wd", "generator", ("paperhead_nostop_nowd",)))
    if not any(r["variant"] == "probegen" or r["tag"] == "paperhead" for r in runs.values()):
        return []
    lines = ["| family | setup | runs | head | mapping | rel. ρ | within-ρ |", "|---|---|---|---|---|---|---|"]
    for family in ("colour", "lsb"):
        for label, variant, tags in setups:
            group = [r for r in runs.values() if r["family"] == family and r["variant"] == variant
                     and r["k"] == 64 and r["tag"] in tags]
            for head in ("lr", "mlp", "rf", "mtl"):
                vals = [[get(x) for g in group if (x := pick(g, "learned", "logp", head))] for _, _, get in METRICS]
                if vals[0]:
                    lines.append(f"| {family} | {label} | {len(vals[0])} | {head} | " + " | ".join(map(fmt, vals)) + " |")
    return lines + [""]


def neural_table(runs: dict) -> list[str]:
    """LSB generator trained through all differentiable kinds vs only the neural ones
    (configs/learned_runs/neural_only.txt): mapping / reliance rho per kind, mean over init seeds, mlp head."""
    setups = (("all differentiable kinds", ("main", "seed1", "seed2")),
              ("neural kinds only", ("neural", "neural_seed1", "neural_seed2")))
    if not any(r["tag"].startswith("neural") for r in runs.values()):
        return []
    lines = ["| trained through | runs | " + " | ".join(KINDS) + " | all |", "|---|---|" + "---|" * (len(KINDS) + 1)]
    for label, tags in setups:
        group = [r for r in runs.values() if r["family"] == "lsb" and r["variant"] == "generator"
                 and r["k"] == 64 and r["tag"] in tags]
        xs = [x for g in group if (x := pick(g, "learned", "logp", "mlp"))]
        if not xs:
            continue
        cells = [f"{np.mean([x['mapping']['acc_by_kind'][k] for x in xs]):.2f} / "
                 f"{np.mean([x['reliance']['spearman_by_kind'][k] for x in xs]):.2f}" for k in KINDS]
        cells.append(f"{np.mean([x['mapping']['acc'] for x in xs]):.3f} / {np.mean([x['reliance']['spearman'] for x in xs]):.3f}")
        lines.append(f"| {label} | {len(xs)} | " + " | ".join(cells) + " |")
    return lines + ["", "Cells: mapping acc / reliance Spearman (mlp head, logp). Colour needs no such run: its "
                    "lr / svm use HOG, so the colour main run already never trained through them.", ""]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="results/learned")
    p.add_argument("--eval", default="eval_s16-19")
    args = p.parse_args()
    root = Path(args.root)
    runs = load(root, args.eval)
    out = [f"# Learned probes: all runs ({args.eval})", "",
           f"{len(runs)} runs. Mapping chance = 0.25. Heads use the fixed hyperparameters from "
           f"{'results/cifar/final/chosen_hparams.json, fitted on CIFAR dev seeds 0-7' if 'cifar' in str(root) else 'results/final/chosen_hparams.json, fitted on seeds 0-15'}"
           " (all 5 model kinds) and scored on the "
           f"evaluation seeds of `{args.eval}`. For eval_s16-19 these seeds also chose the stopping epoch, so "
           "learned probes are slightly favoured there; the clean test is eval_s20-23.", "",
           "## Runs", "", "| run | best epoch | validation score |", "|---|---|---|"]
    for name, r in runs.items():
        best = r["config"].get("best") or {}
        out.append(f"| {name} | {r['config'].get('best_epoch')} | {best.get('score', float('nan')):.3f} |")
    out += ["", "## Main runs: learned vs random probes (logp descriptor)", ""]
    for family in ("colour", "lsb"):
        for variant in ("generator", "direct"):
            out += main_table(runs, family, variant)
    out += ["## ProbeGen paper architecture vs ours (post-hoc; logp; mean ± sd over seeds)", ""] + paper_table(runs)
    out += ["## Ablations (probe-init seed 0; logp; random_mix at the same k)", ""] + ablation_table(runs)
    if (nt := neural_table(runs)):
        out += ["## Transfer: LSB generator trained only through neural targets", ""] + nt
    out += ["## Learned probes by target kind (main runs, seed 0, logp, mlp head; mapping / rel. ρ)", "",
            "| run | " + " | ".join(KINDS) + " |", "|---" * (len(KINDS) + 1) + "|"]
    for name, r in runs.items():
        if (r["tag"] not in ("main", "paper", "paperhead", "neural") and "nostop" not in r["tag"]) or r["k"] != 64:
            continue
        x = pick(r, "learned", "logp", "mlp")
        acc, rho = x["mapping"]["acc_by_kind"], x["reliance"]["spearman_by_kind"]
        out.append(f"| {name} | " + " | ".join(f"{acc[k]:.2f} / {rho[k]:.2f}" if k in acc else "-" for k in KINDS) + " |")
    path = root / f"SUMMARY_{args.eval}.md"
    path.write_text("\n".join(out) + "\n")
    print(f"written {path}")


if __name__ == "__main__":
    main()
