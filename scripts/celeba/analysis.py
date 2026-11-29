"""Post-hoc CelebA analyses (2026-11-20, after the locked test seeds were scored once).

    .venv/bin/python scripts/celeba/analysis.py ablation   # probe-type ablation, dev seeds, leave-one-seed-out
    .venv/bin/python scripts/celeba/analysis.py holdout    # leave-one-kind/backbone/head-out, dev seeds
    .venv/bin/python scripts/celeba/analysis.py audit      # direct-audit baseline from labelled face probes
    .venv/bin/python scripts/celeba/analysis.py bootstrap  # 95 % CIs from saved test predictions (+ audit)
    .venv/bin/python scripts/celeba/analysis.py confusion  # mapping confusion + attribute spill-over (test)
    .venv/bin/python scripts/celeba/analysis.py ood        # detector trained on the dev zoo -> unseen backbone
    .venv/bin/python scripts/celeba/analysis.py all        # everything (run order: audit, bootstrap, confusion, ablation, holdout, ood)

Rules: nothing is tuned. Every detector uses the hyperparameters in results/celeba/meta/chosen_hparams.json
(chosen on dev seeds, tier0/logp) and is refitted per fold. ablation and holdout use dev seeds only
(folds grouped by seed). bootstrap and confusion only read the saved test predictions (no refit, test
seeds not re-scored). audit fits nothing (it reads probe outputs; it is scored on dev and test models).
ood trains on all dev models of the main zoo and scores the out-of-zoo models (zoo part "ood",
artifacts/celeba/zoo_ood: a backbone never seen in training) once. Main rho grid only (1.0 excluded).
Outputs: <results_dir>/analysis/<step>/{summary.md, *.csv, *.json}.
"""

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

from shortcut_probe.celeba import descriptors
from shortcut_probe.celeba.audit import FACE_TYPES, confusion, direct_audit, probe_labels, spillover
from shortcut_probe.celeba.config import load_config
from shortcut_probe.celeba.splits import mappings
from shortcut_probe.celeba.zoo import part_root
from shortcut_probe.detector import HEADS
from shortcut_probe.detector.bootstrap import design_order, interval, replicate_scores, two_stage_indices
from shortcut_probe.detector.meta import fit_predict_fixed, mapping_metrics, reliance_metrics
from shortcut_probe.probes.descriptor import featurize
from shortcut_probe.utils.seeding import derive_rng

KEY_BOOTSTRAP = 40  # same purpose as final_report.py
N_BOOT = 2000
METRICS = ("mapping_acc", "reliance_spearman", "reliance_within_rho")
# probe groups beyond the config's tiers (ablation): single types, the random-pixel pair, the face pair
ABLATION_GROUPS = {"noise": ["noise"], "smooth": ["smooth"], "random": ["noise", "smooth"],
                   "faces": ["faces"], "faces_noisy": ["faces_noisy"], "faces_both": ["faces", "faces_noisy"]}
TRANSFER_GROUPS = ("tier0", "random", "tier1", "tier2")
AUDIT_SETS = {"audit_tier2": ["faces_conflict"], "audit_faces_all": list(FACE_TYPES)}
STEPS = ("audit", "bootstrap", "confusion", "ablation", "holdout", "ood")  # run order (bootstrap reads audit)


# ------------------------------------------------------------------ shared helpers

def fmt(v) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def desc_path(cfg, tag: str = "") -> Path:
    return cfg.out_dir / "descriptors" / f"descriptors{tag}_k{cfg.probe_k}_s{cfg.seed}.npz"


def all_groups(cfg) -> dict:
    return {**cfg.probe_groups, **ABLATION_GROUPS}


def load(cfg, tag: str = "", build_root: Path | None = None):
    """(logp, meta) with typed meta columns and a main-grid mask; builds the file from build_root if missing."""
    path = desc_path(cfg, tag)
    if not path.exists():
        if build_root is None or not build_root.exists():
            raise SystemExit(f"{path} missing (run scripts/celeba/meta.py --build, or train the zoo part first)")
        logp, meta = descriptors.collect([build_root], cfg.probe_kinds)
        descriptors.save(path, logp, meta, {"probe_kinds": cfg.probe_kinds, "k": cfg.probe_k, "seed": cfg.seed})
        print(f"descriptors -> {path}", flush=True)
    logp, meta, _ = descriptors.load(path)
    meta = dict(meta)
    for k, t in (("rho", float), ("seed", int), ("mapping_id", int), ("attribute_index", int), ("reliance", float)):
        meta[k] = meta[k].astype(t)
    main = ~np.isin(meta["rho"], list(cfg.extra_rhos))
    return logp, meta, main


def sub(meta: dict, mask) -> dict:
    return {k: v[mask] for k, v in meta.items()}


def feats(logp: dict, kinds, variant: str, mask) -> np.ndarray:
    return np.concatenate([featurize(logp[k][mask], variant) for k in kinds], axis=1)


def load_hparams(cfg) -> dict:
    path = cfg.results_dir / "meta" / "chosen_hparams.json"
    if not path.exists():
        raise SystemExit(f"{path} missing: run scripts/celeba/meta.py --tune first")
    return json.loads(path.read_text())["heads"]


def attribute_acc(true, pred) -> float:
    return float((np.asarray(pred, int) // 2 == np.asarray(true, int) // 2).mean())


def score(meta: dict, p_map, p_rel) -> dict:
    by = {"rho": meta["rho"], "kind": meta["kind"]}
    return {"mapping": mapping_metrics(meta["mapping_id"], np.asarray(p_map), by),
            "reliance": reliance_metrics(meta["reliance"], np.asarray(p_rel, float), meta["rho"], by),
            "attribute_acc": attribute_acc(meta["mapping_id"], p_map)}


def _fit(x, tr, te, y_map, y_rel, head, hp):
    return fit_predict_fixed(x[tr], y_map[tr], y_rel[tr], x[te], head, hp)


def run_folds(jobs: list, n_jobs: int) -> list:
    """jobs = [(x, train idx, test idx, y_map, y_rel, head, hparams)] -> [(p_map, p_rel)]; x is shared."""
    return Parallel(n_jobs=n_jobs, verbose=0)(delayed(_fit)(*j) for j in jobs)


def table_lines(rows, cols=("mapping acc", "attribute acc", "reliance Spearman", "within-ρ", "R²")):
    lines = ["| probes | variant | head | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for r in rows:
        s = r["score"]
        vals = [s["mapping"]["acc"], s["attribute_acc"], s["reliance"]["spearman"],
                s["reliance"]["spearman_within_rho"], s["reliance"]["r2"]]
        lines.append(f"| {r['probes']} | {r['variant']} | {r['head']} | " + " | ".join(fmt(v) for v in vals[:len(cols)]) + " |")
    return lines


def by_kind_lines(rows, kinds):
    lines = ["| probes | variant | head | " + " | ".join(kinds) + " |", "|---|---|---|" + "---|" * len(kinds)]
    for r in rows:
        s = r["score"]
        cells = [f"{fmt(s['mapping']['acc_by_kind'].get(k))} / {fmt(s['reliance']['spearman_by_kind'].get(k))}"
                 for k in kinds]
        lines.append(f"| {r['probes']} | {r['variant']} | {r['head']} | " + " | ".join(cells) + " |")
    return lines


def write(out: Path, name: str, lines: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def slim(rows):
    return [{k: v for k, v in r.items() if k not in ("pred",)} for r in rows]


# ------------------------------------------------------------------ 1. probe-type ablation (dev)

def step_ablation(cfg, args) -> None:
    logp, meta, main = load(cfg)
    dev = main & np.isin(meta["seed"], list(cfg.dev_seeds))
    md, hp = sub(meta, dev), load_hparams(cfg)
    seeds = md["seed"]
    folds = [(np.flatnonzero(seeds != s), np.flatnonzero(seeds == s)) for s in np.unique(seeds)]
    keys, jobs = [], []
    for g, kinds in all_groups(cfg).items():
        for v in args.variants:
            x = feats(logp, kinds, v, dev)
            for h in args.heads:
                for tr, te in folds:
                    keys.append((g, v, h, te))
                    jobs.append((x, tr, te, md["mapping_id"], md["reliance"], h, hp[h]))
    print(f"ablation: {len(jobs)} fits ({int(dev.sum())} dev models, {len(folds)} folds)", flush=True)
    preds = defaultdict(lambda: [np.empty(int(dev.sum()), int), np.empty(int(dev.sum()))])
    for (g, v, h, te), (pm, pr) in zip(keys, run_folds(jobs, args.jobs)):
        preds[(g, v, h)][0][te], preds[(g, v, h)][1][te] = pm, pr
    rows = [{"probes": g, "variant": v, "head": h, "score": score(md, *preds[(g, v, h)])} for (g, v, h) in preds]
    out = cfg.results_dir / "analysis" / "ablation"
    order = list(all_groups(cfg))
    rows.sort(key=lambda r: (order.index(r["probes"]), args.variants.index(r["variant"]), args.heads.index(r["head"])))
    (out / "results.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(slim(rows), indent=1, default=float))
    kinds = sorted(set(md["kind"].tolist()))
    groups_txt = "; ".join(f"{g} = {'+'.join(k)}" for g, k in all_groups(cfg).items())
    write(out, "summary.md", [
        "# CelebA probe-type ablation — dev seeds, leave-one-seed-out (post-hoc)", "",
        f"{int(dev.sum())} dev models (seeds {cfg.dev_seeds[0]}-{cfg.dev_seeds[-1]}), main ρ grid; fixed hyperparameters "
        f"from meta/chosen_hparams.json, refitted per fold (nothing tuned). Probe groups: {groups_txt}. "
        f"Chance mapping {1 / cfg.num_mappings:.3f}. Run {datetime.now():%Y-%m-%d %H:%M}.", "",
        *table_lines(rows), "", "## By model kind (mapping acc / reliance Spearman)", "",
        *by_kind_lines([r for r in rows if r["variant"] == "logp"], kinds)])


# ------------------------------------------------------------------ 2. hold-out transfer (dev)

def groupings(meta: dict) -> dict[str, np.ndarray]:
    return {"kind": meta["kind"], "backbone": meta["backbone"], "head": meta["head"]}


def step_holdout(cfg, args) -> None:
    logp, meta, main = load(cfg)
    dev = main & np.isin(meta["seed"], list(cfg.dev_seeds))
    md, hp = sub(meta, dev), load_hparams(cfg)
    n = int(dev.sum())
    seed_folds = list(GroupKFold(n_splits=args.seed_folds).split(np.zeros(n), groups=md["seed"]))
    grp = groupings(md)
    keys, jobs = [], []
    for g in TRANSFER_GROUPS:
        x = feats(logp, all_groups(cfg)[g], "logp", dev)
        for h in args.heads:
            for fi, (tr, te) in enumerate(seed_folds):
                keys.append(("reference", "-", g, h, te))
                jobs.append((x, tr, te, md["mapping_id"], md["reliance"], h, hp[h]))
                for gname, values in grp.items():
                    for val in np.unique(values):
                        tr_h, te_h = tr[values[tr] != val], te[values[te] == val]
                        if len(te_h) and len(np.unique(md["mapping_id"][tr_h])) == cfg.num_mappings:
                            keys.append((gname, str(val), g, h, te_h))
                            jobs.append((x, tr_h, te_h, md["mapping_id"], md["reliance"], h, hp[h]))
    print(f"holdout: {len(jobs)} fits ({n} dev models, {args.seed_folds} seed folds)", flush=True)
    ref = defaultdict(lambda: [np.full(n, -1), np.full(n, np.nan)])
    held = defaultdict(lambda: [np.full(n, -1), np.full(n, np.nan)])
    for (gname, val, g, h, te), (pm, pr) in zip(keys, run_folds(jobs, args.jobs)):
        store = ref[(g, h)] if gname == "reference" else held[(gname, val, g, h)]
        store[0][te], store[1][te] = pm, pr
    rows = []
    for (gname, val, g, h), (pm, pr) in held.items():
        sel = grp[gname] == val
        m = sub(md, sel)
        rp, rr = ref[(g, h)][0][sel], ref[(g, h)][1][sel]
        rows.append({"grouping": gname, "held_out": val, "probes": g, "head": h, "n_test": int(sel.sum()),
                     "held": score(m, pm[sel], pr[sel]), "reference": score(m, rp, rr)})
    out = cfg.results_dir / "analysis" / "holdout"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(
        [{**{k: v for k, v in r.items() if k not in ("held", "reference")},
          **{f"{w}_{m}": r[w][key][sub_k] for w in ("held", "reference")
             for m, (key, sub_k) in {"mapping_acc": ("mapping", "acc"), "reliance_spearman": ("reliance", "spearman"),
                                     "reliance_within_rho": ("reliance", "spearman_within_rho")}.items()}}
         for r in rows], indent=1, default=float))
    lines = ["# CelebA hold-out transfer — dev seeds (post-hoc)", "",
             f"{n} dev models, {args.seed_folds} seed-grouped folds. For each held-out group G (a model kind, a "
             "backbone family incl. its fine-tuned models, or a head type) and fold F: the detector is fitted on dev "
             "models NOT in G and NOT in F's seeds and predicts G's models in F's seeds (held out). Reference: the same "
             "fold fitted on every kind (G included) — the in-distribution number on the same test models. Fixed "
             "hyperparameters (meta/chosen_hparams.json), logp descriptor. Cells: held-out / reference. "
             f"Run {datetime.now():%Y-%m-%d %H:%M}.", ""]
    for gname in ("kind", "backbone", "head"):
        vals = sorted({r["held_out"] for r in rows if r["grouping"] == gname})
        for metric, (key, sk), title in (("mapping", ("mapping", "acc"), "mapping accuracy"),
                                         ("reliance", ("reliance", "spearman"), "reliance Spearman")):
            lines += [f"## Held out by {gname}: {title}", "",
                      "| probes | head | " + " | ".join(vals) + " |", "|---|---|" + "---|" * len(vals)]
            for g in TRANSFER_GROUPS:
                for h in args.heads:
                    cells = []
                    for v in vals:
                        r = next((r for r in rows if r["grouping"] == gname and r["held_out"] == v
                                  and r["probes"] == g and r["head"] == h), None)
                        cells.append("–" if r is None else f"{fmt(r['held'][key][sk])} / {fmt(r['reference'][key][sk])}")
                    lines.append(f"| {g} | {h} | " + " | ".join(cells) + " |")
            lines.append("")
    write(out, "summary.md", lines)


# ------------------------------------------------------------------ 3. direct-audit baseline

def labels_path(cfg) -> Path:
    return cfg.results_dir / "analysis" / "audit" / "probe_labels.json"


def get_labels(cfg) -> dict:
    path = labels_path(cfg)
    if path.exists():
        raw = json.loads(path.read_text())
    else:
        from shortcut_probe.celeba.attrs import load_attr_table
        lab = probe_labels(load_attr_table(cfg.data_dir), cfg)
        raw = {k: {a: v.tolist() for a, v in d.items()} for k, d in lab.items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(raw))
    return {k: {a: np.asarray(v, dtype=np.int64) for a, v in d.items()} for k, d in raw.items()}


def audit_rows(cfg, logp, meta, mask, labels) -> tuple[list, dict]:
    m = sub(meta, mask)
    lp = {k: v[mask] for k, v in logp.items()}
    rows, preds = [], {}
    for name, kinds in AUDIT_SETS.items():
        a = direct_audit(lp, labels, kinds, cfg, rho=m["rho"])
        for est in ("gap", "rho"):
            p_rel = a["reliance_gap"] if est == "gap" else a["reliance_rho"]
            rows.append({"probes": name, "variant": "direct", "head": est, "n_probes": len(kinds) * cfg.probe_k,
                         "score": score(m, a["mapping"], p_rel)})
            preds[(name, "direct", est)] = (a["mapping"], p_rel)
    return rows, preds


def step_audit(cfg, args) -> None:
    logp, meta, main = load(cfg)
    labels = get_labels(cfg)
    out = cfg.results_dir / "analysis" / "audit"
    lines = ["# CelebA direct-audit baseline (post-hoc; no meta-classifier, nothing fitted)", "",
             "An auditor with tier-2 knowledge (target labels + candidate attributes of the probes) measures each model "
             "directly: for every candidate mapping, the gap in true-class probability between probes where the attribute "
             "agrees with the class and probes where it disagrees (celeba/audit.py). Mapping = largest gap. Reliance: "
             "`gap` = the largest gap (ρ unknown), `rho` = (ρ − 1/2) × gap with the TRUE ρ (oracle). Probe sets: "
             f"audit_tier2 = faces_conflict ({cfg.probe_k} faces, the tier-2 meta-classifier's input); audit_faces_all = "
             f"all four face types ({4 * cfg.probe_k} faces, labelled). Run {datetime.now():%Y-%m-%d %H:%M}.", ""]
    for split, seeds in (("dev", cfg.dev_seeds), ("test", cfg.test_seeds)):
        mask = main & np.isin(meta["seed"], list(seeds))
        rows, preds = audit_rows(cfg, logp, meta, mask, labels)
        lines += [f"## {split} seeds ({int(mask.sum())} models)", "", *table_lines(rows), "",
                  "By model kind (mapping acc / reliance Spearman):", "",
                  *by_kind_lines(rows, sorted(set(meta["kind"][mask].tolist()))), ""]
        if split == "test":
            m = sub(meta, mask)
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "predictions_test.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["probes", "variant", "head", "id", "kind", "rho", "seed", "mapping_true", "mapping_pred",
                            "reliance_true", "reliance_pred"])
                for (g, v, h), (pm, pr) in preds.items():
                    for i in range(len(m["id"])):
                        w.writerow([g, v, h, m["id"][i], m["kind"][i], m["rho"][i], m["seed"][i], m["mapping_id"][i],
                                    int(pm[i]), f"{m['reliance'][i]:.4f}", f"{pr[i]:.6f}"])
    write(out, "summary.md", lines)


# ------------------------------------------------------------------ 4. bootstrap CIs (saved test predictions)

def read_predictions(path: Path) -> tuple[dict, dict]:
    rows = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[(r["probes"], r["variant"], r["head"])].append(r)
    first = next(iter(rows.values()))
    models = {"id": np.array([r["id"] for r in first]), "seed": np.array([int(r["seed"]) for r in first]),
              "rho": np.array([float(r["rho"]) for r in first]), "kind": np.array([r["kind"] for r in first]),
              "mapping_true": np.array([int(r["mapping_true"]) for r in first]),
              "reliance_true": np.array([float(r["reliance_true"]) for r in first])}
    order = {i: n for n, i in enumerate(models["id"])}
    settings = {}
    for key, rs in rows.items():
        idx = np.array([order[r["id"]] for r in rs])
        if len(idx) != len(order) or len(set(idx.tolist())) != len(order):
            raise SystemExit(f"{path}: {key} does not cover every model exactly once")
        mp, rp = np.empty(len(idx), int), np.empty(len(idx))
        mp[idx] = [int(r["mapping_pred"]) for r in rs]
        rp[idx] = [float(r["reliance_pred"]) for r in rs]
        settings[key] = {"mapping_pred": mp, "reliance_pred": rp}
    return settings, models


def step_bootstrap(cfg, args) -> None:
    settings, models = read_predictions(cfg.results_dir / "meta" / "test" / "predictions.csv")
    audit_path = cfg.results_dir / "analysis" / "audit" / "predictions_test.csv"
    if audit_path.exists():
        a_set, a_models = read_predictions(audit_path)
        order = {i: n for n, i in enumerate(a_models["id"])}
        perm = np.array([order[i] for i in models["id"]])
        settings.update({k: {kk: vv[perm] for kk, vv in v.items()} for k, v in a_set.items()})
    else:
        print(f"note: {audit_path} missing (run the audit step first to compare against it)")
    rng = derive_rng(cfg.seed, KEY_BOOTSTRAP)
    idx, blocks = two_stage_indices(models["seed"], models["rho"], args.n_boot, rng)
    pidx, _ = design_order(models["seed"], models["rho"])
    reps, points = {}, {}
    for key, p in settings.items():
        a = (models["mapping_true"], p["mapping_pred"], models["reliance_true"], p["reliance_pred"])
        reps[key] = replicate_scores(idx, blocks, *a)
        points[key] = {m: float(v[0]) for m, v in replicate_scores(pidx, blocks, *a).items()}
    scores = [{"probes": k[0], "variant": k[1], "head": k[2], "metric": m, "estimate": points[k][m],
               **dict(zip(("lo", "hi"), interval(reps[k][m])))} for k in settings for m in METRICS]
    diffs = []

    def diff(a, b, label):
        if a in reps and b in reps:
            for m in METRICS:
                d = reps[a][m] - reps[b][m]
                diffs.append({"comparison": label, "metric": m, "estimate": points[a][m] - points[b][m],
                              **dict(zip(("lo", "hi"), interval(d))), "share_above_0": float(np.nanmean(d > 0))})

    heads = [h for h in HEADS if any(k[2] == h for k in settings)]
    for t in cfg.probe_groups:
        for h in heads:
            diff((t, "logp", h), (t, "entropy", h), f"{t} {h}: logp - entropy")
        for i, h1 in enumerate(heads):
            for h2 in heads[i + 1:]:
                diff((t, "logp", h2), (t, "logp", h1), f"{t} logp: {h2} - {h1}")
    for h in heads:
        for est in ("gap", "rho"):
            diff(("tier2", "logp", h), ("audit_tier2", "direct", est), f"tier2 {h} - direct audit tier2 ({est})")
            diff(("tier0", "logp", h), ("audit_faces_all", "direct", est), f"tier0 {h} - direct audit all faces ({est})")
    out = cfg.results_dir / "analysis" / "bootstrap"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("scores.csv", scores), ("diffs.csv", diffs)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    tab = {(r["probes"], r["variant"], r["head"], r["metric"]): r for r in scores}
    ci = lambda r: f"{r['estimate']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"
    lines = ["# CelebA test seeds — 95 % bootstrap intervals (post-hoc, from saved predictions)", "",
             f"Two-stage seed bootstrap (detector/bootstrap.py, {args.n_boot} replicates, rng key {KEY_BOOTSTRAP}) over "
             f"the {len(models['id'])} test models (seeds {sorted(set(models['seed'].tolist()))}); same replicates for every "
             "setting, so differences are paired. Nothing refitted, test seeds not re-scored. With only 4 test seeds "
             "the intervals are wide. A difference is called clear when its interval excludes 0.", "",
             "| probes | variant | head | mapping acc | reliance Spearman | within-ρ Spearman |", "|---|---|---|---|---|---|"]
    for k in settings:
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | " + " | ".join(ci(tab[(*k, m)]) for m in METRICS) + " |")
    lines += ["", "## Paired differences", "", "| comparison | metric | estimate [95 % CI] | share > 0 |", "|---|---|---|---|"]
    for d in diffs:
        lines.append(f"| {d['comparison']} | {d['metric']} | {ci(d)} | {d['share_above_0']:.2f} |")
    write(out, "summary.md", lines)


# ------------------------------------------------------------------ 5. confusion + spill-over (test)

def step_confusion(cfg, args) -> None:
    settings, models = read_predictions(cfg.results_dir / "meta" / "test" / "predictions.csv")
    names = [m.name for m in mappings(cfg)]
    out = cfg.results_dir / "analysis" / "confusion"
    lines = ["# CelebA mapping errors and attribute spill-over — test seeds (post-hoc, saved predictions)", "",
             "Rows = planted mapping, columns = predicted; counts over the test models (main ρ grid).", ""]
    summary = []
    for t in cfg.probe_groups:
        for h in HEADS:
            key = (t, "logp", h)
            if key not in settings:
                continue
            pred, true = settings[key]["mapping_pred"], models["mapping_true"]
            c = confusion(true, pred, cfg.num_mappings)
            wrong = pred != true
            same_attr = wrong & (pred // 2 == true // 2)
            summary.append((t, h, int(wrong.sum()), int(same_attr.sum()), int((wrong & ~same_attr).sum())))
            if t == "tier0":
                lines += [f"## tier0 / logp / {h}", "", "| planted \\ predicted | " + " | ".join(names) + " |",
                          "|---|" + "---|" * len(names)]
                lines += [f"| {names[i]} | " + " | ".join(str(v) if v else "·" for v in c[i]) + " |" for i in range(len(names))]
                err_rho = {f"{r:g}": int(wrong[models['rho'] == r].sum()) for r in np.unique(models["rho"])}
                err_kind = {str(k): int(wrong[models['kind'] == k].sum()) for k in np.unique(models["kind"]) if wrong[models['kind'] == k].any()}
                lines += ["", f"Errors by ρ: {err_rho}; by kind: {err_kind}", ""]
    lines += ["## Error types (logp)", "", "| probes | head | errors | right attribute, wrong direction | wrong attribute |",
              "|---|---|---|---|---|"]
    lines += [f"| {t} | {h} | {n} | {s} | {o} |" for t, h, n, s, o in summary]

    logp, meta, main = load(cfg)
    test = main & np.isin(meta["seed"], list(cfg.test_seeds))
    mt = sub(meta, test)
    sp = spillover(mt, cfg.attributes)
    lines += ["", "## Spill-over: mean reliance on each candidate attribute, by planted attribute (test models)", "",
              "Reliance on attribute X = reliance computed with X as if it were the shortcut, in the direction that makes "
              "it largest (splits.attribute_reliance), on the full test partition.", "",
              "| planted \\ measured | " + " | ".join(cfg.attributes) + " |", "|---|" + "---|" * len(cfg.attributes)]
    lines += [f"| {a} | " + " | ".join(fmt(v) for v in sp[i]) + " |" for i, a in enumerate(cfg.attributes)]
    hi = mt["rho"] >= 0.98
    sp_hi = spillover(sub(mt, hi), cfg.attributes)
    lines += ["", "Same, ρ ≥ 0.98 only:", "", "| planted \\ measured | " + " | ".join(cfg.attributes) + " |",
              "|---|" + "---|" * len(cfg.attributes)]
    lines += [f"| {a} | " + " | ".join(fmt(v) for v in sp_hi[i]) + " |" for i, a in enumerate(cfg.attributes)]

    key = ("tier0", "logp", "mlp")
    if key in settings:
        order = {i: n for n, i in enumerate(mt["id"])}
        perm = np.array([order[i] for i in models["id"]])
        pred = settings[key]["mapping_pred"]
        wrong_attr = (pred // 2) != (models["mapping_true"] // 2)
        if wrong_attr.any():
            rel_planted = mt["reliance"][perm][wrong_attr]
            rel_pred = np.array([mt[f"reliance_any_{cfg.attributes[p // 2]}"][perm][i]
                                 for i, p in zip(np.flatnonzero(wrong_attr), pred[wrong_attr])])
            lines += ["", f"## Wrong-attribute errors (tier0 / logp / mlp): {int(wrong_attr.sum())} models", "",
                      f"Median reliance on the planted attribute {np.median(rel_planted):.3f}; on the predicted attribute "
                      f"{np.median(rel_pred):.3f}; predicted ≥ planted in {int((rel_pred >= rel_planted).sum())} of "
                      f"{len(rel_pred)}. Median ρ of these models {np.median(models['rho'][wrong_attr]):g}."]
    write(out, "summary.md", lines)


# ------------------------------------------------------------------ 6. out-of-zoo backbone

def step_ood(cfg, args) -> None:
    logp, meta, main = load(cfg)
    lo, mo, main_o = load(cfg, "_ood", part_root(cfg, "ood"))
    dev = main & np.isin(meta["seed"], list(cfg.dev_seeds))
    md, mt, hp = sub(meta, dev), sub(mo, main_o), load_hparams(cfg)
    print(f"ood: train on {int(dev.sum())} dev models of {sorted(set(md['kind'].tolist()))}; "
          f"score {int(main_o.sum())} models of {sorted(set(mt['kind'].tolist()))}", flush=True)
    keys, jobs = [], []
    for g in TRANSFER_GROUPS:
        for v in args.variants:
            x_d, x_o = feats(logp, all_groups(cfg)[g], v, dev), feats(lo, all_groups(cfg)[g], v, main_o)
            x = np.concatenate([x_d, x_o])
            tr, te = np.arange(len(x_d)), np.arange(len(x_d), len(x))
            y_map = np.concatenate([md["mapping_id"], mt["mapping_id"]])
            y_rel = np.concatenate([md["reliance"], mt["reliance"]])
            for h in args.heads:
                keys.append((g, v, h))
                jobs.append((x, tr, te, y_map, y_rel, h, hp[h]))
    rows = [{"probes": g, "variant": v, "head": h, "score": score(mt, pm, pr), "pred": (pm, pr)}
            for (g, v, h), (pm, pr) in zip(keys, run_folds(jobs, args.jobs))]
    labels = get_labels(cfg)
    a_rows, a_preds = audit_rows(cfg, lo, mo, main_o, labels)
    out = cfg.results_dir / "analysis" / "ood"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["probes", "variant", "head", "id", "kind", "rho", "seed", "mapping_true", "mapping_pred",
                    "reliance_true", "reliance_pred"])
        for (g, v, h), (pm, pr) in [((r["probes"], r["variant"], r["head"]), r["pred"]) for r in rows] + list(a_preds.items()):
            for i in range(len(mt["id"])):
                w.writerow([g, v, h, mt["id"][i], mt["kind"][i], mt["rho"][i], mt["seed"][i], mt["mapping_id"][i],
                            int(pm[i]), f"{mt['reliance'][i]:.4f}", f"{pr[i]:.6f}"])
    (out / "results.json").write_text(json.dumps(slim(rows + a_rows), indent=1, default=float))
    from scipy.stats import spearmanr
    rho_only = spearmanr(mt["rho"], mt["reliance"]).statistic
    rel_by_rho = {f"{r:g}": float(mt["reliance"][mt["rho"] == r].mean()) for r in np.unique(mt["rho"])}
    write(out, "summary.md", [
        "# CelebA out-of-zoo test: unseen backbone (scored once, post-hoc design)", "",
        f"Detector fitted on all {int(dev.sum())} dev models of the main zoo (fixed hyperparameters, meta/chosen_hparams.json) "
        f"and applied to {int(main_o.sum())} models on backbone(s) {list(cfg.ood_backbones)} that no detector ever saw "
        f"(heads lr/svm/mlp, seeds {list(cfg.ood_seeds)}, main ρ grid). Mean reliance by ρ: {rel_by_rho}. Baselines: "
        f"chance {1 / cfg.num_mappings:.3f}, ρ-only reliance Spearman {rho_only:.3f}. Direct-audit rows need no "
        f"training (see audit/summary.md). Run {datetime.now():%Y-%m-%d %H:%M}.", "",
        *table_lines(rows + a_rows), "", "## By model kind (mapping acc / reliance Spearman)", "",
        *by_kind_lines(rows + a_rows, sorted(set(mt["kind"].tolist())))])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("steps", nargs="+", choices=[*STEPS, "all"])
    p.add_argument("--config", default=None)
    p.add_argument("--heads", nargs="*", default=list(HEADS), choices=list(HEADS))
    p.add_argument("--variants", nargs="*", default=["logp", "entropy"], choices=["logp", "centred", "entropy"])
    p.add_argument("--seed-folds", type=int, default=4, help="holdout: seed-grouped folds")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--jobs", type=int, default=-1)
    args = p.parse_args()
    cfg = load_config(args.config)
    steps = STEPS if "all" in args.steps else [s for s in STEPS if s in args.steps]
    for s in steps:
        print(f"== {s}", flush=True)
        globals()[f"step_{s}"](cfg, args)


if __name__ == "__main__":
    main()
