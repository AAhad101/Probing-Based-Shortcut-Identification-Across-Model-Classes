"""CelebA step 1: check the data, report attribute statistics, check that every (mapping, rho) can be
sampled, and build the fixed probe images.

    .venv/bin/python scripts/celeba/prepare.py                  # configs/celeba.yaml
    .venv/bin/python scripts/celeba/prepare.py --stats-only     # no probes (no images needed)

Writes <results_dir>/data/{stats.md, feasibility.json}, <out_dir>/probes/probes_k<k>_s<seed>.npz and
<results_dir>/data/probes_preview.png. Exits 2 if some (mapping, rho) cannot be sampled with the
configured n_train / n_val (the report gives the largest size that would fit), unless
--allow-infeasible.
"""

import argparse
import json
import sys

import numpy as np
from PIL import Image

from shortcut_probe.celeba.attrs import load_attr_table
from shortcut_probe.celeba.config import load_config
from shortcut_probe.celeba.images import ImageSource, find_image_source
from shortcut_probe.celeba.probes import TIERS, make_probes, probes_path, save_probes
from shortcut_probe.celeba.splits import feasibility, probe_pool


def phi(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def stats_report(table, cfg) -> list[str]:
    train = table.partition == 0
    y = table.column(cfg.target)
    lines = [f"# CelebA statistics (target {cfg.target}, candidates {', '.join(cfg.attributes)})", "",
             f"{len(table)} images: train {int(train.sum())}, val {int((table.partition == 1).sum())} "
             f"(of which {len(probe_pool(table, cfg))} reserved for probes), test {int((table.partition == 2).sum())}.",
             "", "## Base rates and natural correlation with the target (official train partition)", "",
             "| attribute | P(attr=1) | phi with target | (t=0,a=0) | (t=0,a=1) | (t=1,a=0) | (t=1,a=1) |",
             "|---|---|---|---|---|---|---|"]
    lines.append(f"| **{cfg.target}** (target) | {y[train].mean():.3f} | – | | | | |")
    for a in cfg.attributes:
        col = table.column(a)
        cells = [int(((y == t) & (col == v) & train).sum()) for t in (0, 1) for v in (0, 1)]
        lines.append(f"| {a} | {col[train].mean():.3f} | {phi(y[train], col[train]):+.3f} | " +
                     " | ".join(str(c) for c in cells) + " |")
    lines += ["", "## Correlation between candidate attributes (phi, train)", "",
              "| | " + " | ".join(cfg.attributes) + " |", "|---|" + "---|" * len(cfg.attributes)]
    for a in cfg.attributes:
        lines.append(f"| {a} | " + " | ".join(f"{phi(table.column(a)[train], table.column(b)[train]):+.2f}"
                                             for b in cfg.attributes) + " |")
    lines += ["", "## Strongest proxies of each candidate among all 40 attributes (|phi|, train)", "",
              "A planted correlation with a candidate also correlates the target with its proxies; the detector's",
              "'true' shortcut can be ambiguous when |phi| is large.", ""]
    for a in cfg.attributes:
        col = table.column(a)[train]
        scores = sorted(((abs(phi(col, table.column(b)[train])), b) for b in table.names if b != a), reverse=True)
        lines.append(f"- **{a}**: " + ", ".join(f"{b} {s:.2f}" for s, b in scores[:4]))
    return lines


def feasibility_report(rows) -> list[str]:
    lines = ["", "## Feasibility of every (mapping, split) at the most demanding rho", "",
             "| mapping | split | n | worst cell (class, attr, rho) | need | have | ok | largest n that fits |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        w = r["worst_cell"]
        lines.append(f"| {r['mapping']} | {r['split']} | {r['n']} | ({w['class']}, {w['attr']}, {w['rho']}) | "
                     f"{w['need']} | {w['have']} | {'yes' if r['ok'] else '**NO**'} | {r['max_n']} |")
    return lines


def preview(probes: dict, path, size: int = 64) -> None:
    kinds = list(probes)
    cols = 8
    sheet = Image.new("RGB", (cols * size, len(kinds) * size), "white")
    for i, k in enumerate(kinds):
        for j in range(min(cols, len(probes[k]))):
            sheet.paste(Image.fromarray(probes[k][j]).resize((size, size)), (j * size, i * size))
    sheet.save(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--stats-only", action="store_true")
    p.add_argument("--allow-infeasible", action="store_true")
    p.add_argument("--force", action="store_true", help="rebuild the probe file even if it exists")
    args = p.parse_args()
    cfg = load_config(args.config)
    table = load_attr_table(cfg.data_dir)
    out = cfg.results_dir / "data"
    out.mkdir(parents=True, exist_ok=True)

    rows = feasibility(table, cfg)
    lines = stats_report(table, cfg) + feasibility_report(rows)
    (out / "stats.md").write_text("\n".join(lines) + "\n")
    (out / "feasibility.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines))
    bad = [r for r in rows if not r["ok"]]

    if not args.stats_only:
        path = probes_path(cfg)
        if path.exists() and not args.force:
            print(f"\nprobes: {path} exists (use --force to rebuild; changing probes after training invalidates the zoo)")
        else:
            source = ImageSource(find_image_source(cfg.data_dir), cfg.image_size)
            probes = make_probes(table, cfg, lambda r: source.read_many(table.files[r]))
            save_probes(path, probes)
            preview(probes, out / "probes_preview.png")
            print(f"\nprobes: {', '.join(f'{k} (tier {TIERS[k]}) {v.shape}' for k, v in probes.items())} -> {path}")
    if bad and not args.allow_infeasible:
        print(f"\n{len(bad)} (mapping, split) combinations cannot be sampled: lower n_train/n_val, drop rho values "
              "or change the candidate attributes in configs/celeba.yaml", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
