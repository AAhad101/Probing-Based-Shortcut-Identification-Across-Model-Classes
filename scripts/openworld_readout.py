"""Open-world per-class cue readout from fixed probes (post-hoc, dev seeds 0-15; openworld/readout.py).

    .venv/bin/python scripts/openworld_readout.py matrix          # zero training, from the saved cue->class matrices
    .venv/bin/python scripts/openworld_readout.py head            # class-equivariant per-class head (needs descriptors)
    .venv/bin/python scripts/openworld_readout.py head_summary    # rewrite head/summary.md from head/models.csv

matrix: reads results/explain/cue_matrix/matrices_<family>.npz (tier-2 cue_only probes; explain_cue_matrix.py)
        and names, for every class, the cue whose cue-only images it is most often given (column argmax),
        or the best one-cue-per-class assignment. Nothing is trained.
head:   for each probe tier, a classifier shared by all classes gets only class c's column of the descriptor
        (log p(c | probe) on the fixed probes, never the class index) and predicts class c's cue. Evaluated
        open-world by leave-one-mapping-out x seed-grouped folds: the held-out mapping's 5 (class, cue)
        pairs never occur in training (the 4 mappings are mutually deranged). Closed-world reference: the
        same folds without removing the mapping. Logistic regression (C tuned by inner seed-grouped CV
        inside the training fold), a random forest (300 trees, fixed) and the detector's 1-hidden-layer
        MLP classifier (detector/mlp_classifier.py grid, tuned the same way). No regressor: the target is a
        cue id per class; reliance stays per model (the main detector). Rows already in head/models.csv
        for heads not refitted now are kept, so `head --heads mlp` adds the MLP without refitting lr/rf.
Main rho grid (1.0 excluded), dev seeds only (detector descriptors as built by detect.py).
Outputs: results/openworld/readout/{matrix,head}/summary.md (+ csv).
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from shortcut_probe.data.build import DatasetBuilder
from shortcut_probe.data.config import PROJECT_ROOT
from shortcut_probe.detector import mlp_classifier
from shortcut_probe.openworld.readout import assign_cues, class_rows, column_argmax, mapping_from_cues
from shortcut_probe.probes import group_kinds, load_descriptors, load_groups
from shortcut_probe.zoo.zoo import DEV_SEEDS, EXTRA_RHOS

KINDS = ("cnn", "mlp", "resnet_linear", "lr", "svm")
OUT = PROJECT_ROOT / "results" / "openworld" / "readout"


def fmt(v) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


def table(rows: list[dict], cols: list[tuple[str, str]], group_by=("kind",)) -> list[str]:
    lines = ["| " + " | ".join(group_by) + " | models | " + " | ".join(c[1] for c in cols) + " |",
             "|" + "---|" * (len(group_by) + 1 + len(cols))]
    def order(v):  # model kinds in KINDS order, "all" last, anything else alphabetically
        return (KINDS.index(v), "") if v in KINDS else ((999, "") if v == "all" else (100, str(v)))
    keys = sorted({tuple(r[g] for g in group_by) for r in rows}, key=lambda k: tuple(order(v) for v in k))
    total = [tuple("all" for _ in group_by)] if len(group_by) == 1 else []  # pooled row only for one grouping
    for key in keys + total:
        rs = [r for r in rows if all(key[i] == "all" or r[g] == key[i] for i, g in enumerate(group_by))]
        if rs:
            lines.append("| " + " | ".join(map(str, key)) + f" | {len(rs)} | " +
                         " | ".join(fmt(float(np.mean([r[c[0]] for r in rs]))) for c in cols) + " |")
    return lines


# ------------------------------------------------------------------ zero-training readout from cue matrices

def step_matrix(args) -> None:
    src = PROJECT_ROOT / "results" / "explain" / "cue_matrix"
    models = {r["id"]: r for r in csv.DictReader(open(src / "models.csv"))}
    lines = ["# Open-world per-class readout from the cue→class matrix (zero training, tier 2, post-hoc)", "",
             "Each model's 5×5 matrix of mean predicted class probabilities over the tier-2 cue_only probes of each cue "
             "(results/explain/cue_matrix, dev seeds 0-15). **per-class**: the cue whose images the class receives most "
             "is the true cue (chance 0.20). **perm.**: best one-cue-per-class assignment (any of 120 permutations). "
             "**all 5**: every class right. **mapping (closed)**: best of the 4 zoo mappings, as in the explanation. "
             "Main ρ grid.", ""]
    for family in ("colour", "lsb"):
        z = np.load(src / f"matrices_{family}.npz")
        mats, ids, mappings = z["matrices"], z["ids"], z["mappings"]
        rows = []
        for mat, i in zip(mats, ids):
            m = models[str(i)]
            if float(m["rho"]) in EXTRA_RHOS:
                continue
            true = mappings[int(m["mapping_true"])]
            col, perm = column_argmax(mat), assign_cues(mat)
            rows.append({"kind": m["kind"], "rho": float(m["rho"]), "class_acc": float((col == true).mean()),
                         "perm_acc": float((perm == true).mean()), "all5": float((col == true).all()),
                         "perm_exact": float((perm == true).all()),
                         "mapping": float(mapping_from_cues(mat[None], mappings)[0] == int(m["mapping_true"]))})
        cols = [("class_acc", "per-class"), ("perm_acc", "perm."), ("all5", "all 5"), ("perm_exact", "perm. exact"),
                ("mapping", "mapping (closed)")]
        lines += [f"## {family}", "", *table(rows, cols), "", "By ρ (all kinds):", "",
                  *table([{**r, "kind": "all"} | {"ρ": f"{r['rho']:g}"} for r in rows], cols, group_by=("ρ",)), ""]
    out = OUT / "matrix"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------ class-equivariant per-class head

def make_head(name: str, inner_cv):
    if name == "lr":
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        return GridSearchCV(pipe, {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]}, cv=inner_cv, n_jobs=1)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=1, random_state=0)
    if name == "mlp":  # the detector's mapping MLP (1 hidden layer) and its grid, tuned on the inner folds
        return mlp_classifier.build(seed=0, cv=inner_cv, n_jobs=1)
    raise ValueError(name)


def _fold(x, y, groups_seed, tr, te, head, num_cues):
    """Fit on rows tr, return [len(te), num_cues] probabilities (columns = cue ids)."""
    inner = list(GroupKFold(n_splits=min(4, len(np.unique(groups_seed[tr])))).split(x[tr], y[tr], groups_seed[tr]))
    model = make_head(head, inner).fit(x[tr], y[tr])
    proba = np.zeros((len(te), num_cues))
    proba[:, model.classes_] = model.predict_proba(x[te])
    return proba


def step_head(args) -> None:
    builder = DatasetBuilder()
    mappings = np.asarray(builder.mappings)
    C, Q = builder.cfg.num_classes, builder.cfg.num_cues
    groups = load_groups("tiers")["groups"]
    lines = head_intro(args)
    results = []
    for family in args.families:
        cache = Path(args.cache) / f"descriptors_{family}_k{args.k}_s0.npz"
        if not cache.exists():
            raise SystemExit(f"{cache} missing (scripts/detect.py --descriptors-only)")
        logp, meta, _ = load_descriptors(cache)
        keep = np.isin(meta["seed"].astype(int), DEV_SEEDS) & ~np.isin(meta["rho"].astype(float), EXTRA_RHOS)
        m_id, seed = meta["mapping_id"].astype(int)[keep], meta["seed"].astype(int)[keep]
        kind, rho = meta["kind"][keep], meta["rho"].astype(float)[keep]
        n = int(keep.sum())
        seed_folds = list(GroupKFold(n_splits=args.seed_folds).split(np.zeros(n), groups=seed))
        for gname in args.groups:
            kinds = group_kinds(groups[gname], family)
            feats = class_rows({k: logp[k][keep] for k in kinds}, kinds, args.variant)   # [n, C, F]
            x = feats.reshape(n * C, -1)
            y = mappings[m_id].reshape(-1)                                               # cue of (model, class)
            row_model = np.repeat(np.arange(n), C)
            row_seed = seed[row_model]
            for head in args.heads:
                for setting in ("open", "closed"):
                    jobs, slots = [], []
                    for tr_m, te_m in seed_folds:
                        held = range(len(mappings)) if setting == "open" else [None]
                        for h in held:
                            tr_mod = tr_m if h is None else tr_m[m_id[tr_m] != h]
                            te_mod = te_m if h is None else te_m[m_id[te_m] == h]
                            tr = np.flatnonzero(np.isin(row_model, tr_mod))
                            te = np.flatnonzero(np.isin(row_model, te_mod))
                            jobs.append(delayed(_fold)(x, y, row_seed, tr, te, head, Q))
                            slots.append(te)
                    proba = np.zeros((n * C, Q))
                    for te, p in zip(slots, Parallel(n_jobs=args.jobs)(jobs)):
                        proba[te] = p
                    scores = proba.reshape(n, C, Q).transpose(0, 2, 1)                   # [n, cues, C]
                    true = mappings[m_id]
                    col, perm = column_argmax(scores), assign_cues(scores)
                    mp = mapping_from_cues(scores, mappings)
                    for i in range(n):
                        results.append({"family": family, "probes": gname, "head": head, "setting": setting,
                                        "kind": str(kind[i]), "rho": float(rho[i]),
                                        "class_acc": float((col[i] == true[i]).mean()),
                                        "perm_acc": float((perm[i] == true[i]).mean()),
                                        "all5": float((col[i] == true[i]).all()), "mapping": float(mp[i] == m_id[i])})
                    print(f"{family} {gname} {head} {setting}: per-class "
                          f"{np.mean([r['class_acc'] for r in results[-n:]]):.3f}", flush=True)
    out = OUT / "head"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "models.csv").exists():  # keep earlier rows for heads / families not refitted now
        done = {(r["family"], r["probes"], r["head"]) for r in results}
        old = [r for r in csv.DictReader(open(out / "models.csv"))
               if (r["family"], r["probes"], r["head"]) not in done]
        for r in old:
            for c in ("rho", "class_acc", "perm_acc", "all5", "mapping"):
                r[c] = float(r[c])
        results = old + results
    with open(out / "models.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    write_head_summary(results, args, lines)


def head_intro(args) -> list[str]:
    return ["# Open-world per-class cue head on fixed probes — dev seeds (post-hoc)", "",
            "Rows are (model, class) pairs; features = class c's column of the descriptor only (log p(c | probe) on the "
            "group's fixed probes; the class index is never a feature), target = the cue that drives class c. "
            f"**open**: leave-one-mapping-out × {args.seed_folds} seed-grouped folds — the held-out mapping's (class, cue) "
            "pairs never occur in training. **closed**: same seed folds, every mapping in training. per-class chance "
            "0.20; perm. = best one-cue-per-class assignment of the predicted probabilities; mapping = best of the 4 zoo "
            "mappings from the same probabilities (closed-world decoding). Main ρ grid, dev seeds 0-15.", ""]


def step_head_summary(args) -> None:
    """Rewrite head/summary.md from head/models.csv (no refit)."""
    rows = list(csv.DictReader(open(OUT / "head" / "models.csv")))
    for r in rows:
        for c in ("rho", "class_acc", "perm_acc", "all5", "mapping"):
            r[c] = float(r[c])
    write_head_summary(rows, args, head_intro(args))


def write_head_summary(results: list[dict], args, lines: list[str]) -> None:
    out = OUT / "head"
    families = [f for f in args.families if any(r["family"] == f for r in results)]
    cols = [("class_acc", "per-class"), ("perm_acc", "perm."), ("all5", "all 5"), ("mapping", "mapping")]
    for family in families:
        lines += [f"## {family}", ""]
        fr = [r for r in results if r["family"] == family]
        lines += table([{**r, "kind": "all"} for r in fr], cols, group_by=("probes", "head", "setting")) + [""]
        lines += ["By model kind (open):", ""]
        lines += table([r for r in fr if r["setting"] == "open"], cols, group_by=("probes", "head", "kind")) + [""]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("steps", nargs="+", choices=["matrix", "head", "head_summary"])
    p.add_argument("--families", nargs="*", default=["colour", "lsb"])
    p.add_argument("--groups", nargs="*", default=["tier0", "tier1", "tier2"])
    p.add_argument("--heads", nargs="*", default=["lr", "rf", "mlp"], choices=["lr", "rf", "mlp"])
    p.add_argument("--variant", default="logp", choices=["logp", "centred"])
    p.add_argument("--cache", default=str(PROJECT_ROOT / "artifacts" / "detector"))
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--seed-folds", type=int, default=4)
    p.add_argument("--jobs", type=int, default=-1)
    args = p.parse_args()
    for s in args.steps:
        {"matrix": step_matrix, "head": step_head, "head_summary": step_head_summary}[s](args)


if __name__ == "__main__":
    main()
