import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from shortcut_probe.detector import HEADS, JOINT, SEPARATE, fit_predict_fixed, mlp_multitask, rf_classifier, tune
from shortcut_probe.detector.final import score_setting, tune_heads
from shortcut_probe.probes import kinds_for, save_descriptors

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "final_eval.py"


@pytest.fixture(autouse=True)
def small_grids(monkeypatch):
    monkeypatch.setattr(rf_classifier, "N_TREES", 30)
    monkeypatch.setattr(rf_classifier, "GRID", {"max_features": ["sqrt"], "min_samples_leaf": [1, 5]})
    monkeypatch.setattr("shortcut_probe.detector.rf_regressor.GRID", rf_classifier.GRID)
    monkeypatch.setattr(mlp_multitask, "GRID", {"hidden": [32], "weight_decay": [1e-3, 1e-1], "lam": [1.0]})
    monkeypatch.setattr(mlp_multitask, "MAX_EPOCHS", 150)


def _planted(seeds, n_per=20, n_feat=20, rng_seed=0):
    """Synthetic descriptors: mapping in features 0-3, reliance in feature 4."""
    rng = np.random.default_rng(rng_seed)
    rows = [(m, s) for s in seeds for m in range(4) for _ in range(n_per // 4)]
    meta = {"mapping_id": np.array([m for m, _ in rows]), "seed": np.array([s for _, s in rows]),
            "rho": rng.choice([0.95, 0.99], size=len(rows)), "reliance": rng.uniform(0, 0.8, size=len(rows)),
            "kind": rng.choice(["cnn", "lr"], size=len(rows))}
    x = rng.normal(size=(len(rows), n_feat))
    x[:, :4] += 6 * np.eye(4)[meta["mapping_id"]]
    x[:, 4] += 20 * meta["reliance"]
    return x, meta


def test_build_fixed_uses_the_given_hparams():
    mods = [m for pair in SEPARATE.values() for m in pair.values()]
    x, meta = _planted((0, 1, 2))
    for mod in mods:
        y = meta["mapping_id"] if mod.TASK == "mapping" else meta["reliance"]
        tuned = mod.build(cv=[(np.arange(30), np.arange(30, 60))]).fit(x, y)
        hp = mod.chosen_hparams(tuned)
        assert hp, mod.__name__
        fixed = mod.build_fixed(hp).fit(x, y)
        assert len(fixed.predict(x)) == len(x)
    assert mlp_multitask.build_fixed({"hidden": 16, "weight_decay": 1e-2, "lam": 1.0}).hidden == 16


@pytest.mark.parametrize("head", HEADS)
def test_tune_then_fixed_fit_finds_planted_signal(head):
    x, meta = _planted((0, 1, 2, 3))
    hp = tune(x, meta["mapping_id"], meta["reliance"], meta["seed"], head)
    assert set(hp) == {"mapping", "reliance"} and hp["mapping"]
    if head in JOINT:
        assert hp["mapping"] == hp["reliance"]
    x_test, meta_test = _planted((16, 17), rng_seed=1)
    res = score_setting(x, meta, x_test, meta_test, head, hp)
    assert res["mapping"]["acc"] > 0.8 and res["reliance"]["spearman"] > 0.8
    assert res["n_test"] == len(x_test) and len(res["predictions"]["reliance"]) == len(x_test)


def test_fixed_hparams_adapt_to_a_smaller_input():
    """The entropy variant has fewer features: same hyperparameters, only the input size changes."""
    x, meta = _planted((0, 1, 2, 3))
    hp = tune_heads(x, meta, ["mlp", "mtl"], log=lambda *_: None)
    x_test, _ = _planted((16, 17), rng_seed=1)
    for head in ("mlp", "mtl"):
        p_map, p_rel = fit_predict_fixed(x[:, :6], meta["mapping_id"], meta["reliance"], x_test[:, :6], head, hp[head])
        assert len(p_map) == len(x_test)
        assert p_rel.min() >= meta["reliance"].min() and p_rel.max() <= meta["reliance"].max()


def _fake_cache(path: Path, family: str, k: int = 4) -> None:
    """Descriptor cache with dev seeds 0-3 and test seeds 16-17, mapping planted in 'mnist'."""
    rng = np.random.default_rng(0)
    seeds = [s for s in (0, 1, 2, 3, 16, 17) for _ in range(12)]
    n = len(seeds)
    mapping = np.array([i % 4 for i in range(n)])
    logits = {kind: rng.normal(size=(n, k, 5)) for kind in kinds_for(family)}
    logits["mnist"][:, :, :4] += 4 * np.eye(4)[mapping][:, None, :]
    logp = {kind: v - np.log(np.exp(v).sum(2, keepdims=True)) for kind, v in logits.items()}
    meta = {"id": np.array([f"m{i}" for i in range(n)]), "seed": np.array(seeds), "mapping_id": mapping,
            "rho": np.array([[0.95, 0.99, 1.0][i % 3] for i in range(n)]),
            "reliance": rng.uniform(0, 0.8, n), "kind": np.array(["cnn", "lr"] * (n // 2))}
    save_descriptors(path, logp, meta, {"k": k, "probe_seed": 0, "kinds": kinds_for(family)})


def _run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), *args])
    runpy.run_path(str(SCRIPT), run_name="__main__")


def test_final_eval_script_tunes_then_scores_once(tmp_path, monkeypatch):
    cache, out = tmp_path / "cache", tmp_path / "final"
    _fake_cache(cache / "descriptors_lsb_k4_s0.npz", "lsb")
    common = ["--cache", str(cache), "--k", "4", "--families", "lsb", "--heads", "lr", "rf", "--out", str(out),
              "--jobs", "1"]
    _run(monkeypatch, "--tune-only", *common)
    hp = json.loads((out / "chosen_hparams.json").read_text())
    assert hp["tune_group"] == "tier0" and set(hp["families"]["lsb"]) == {"lr", "rf"}
    assert not (out / "results.csv").exists()  # tuning never touches the test seeds

    _run(monkeypatch, "--score-test", "--hparams", str(out / "chosen_hparams.json"), *common)
    lines = (out / "results.csv").read_text().splitlines()
    assert len(lines) == 1 + 3 * 3 * 2  # tiers x variants x heads
    n_test = int(lines[1].split(",")[5])
    assert n_test == 16  # seeds 16-17, rho = 1.0 excluded
    tier0 = [l for l in lines[1:] if l.startswith("lsb,tier0,logp,lr")][0]
    assert float(tier0.split(",")[7]) > 0.8  # planted mapping is found on the test seeds
    preds = (out / "predictions_lsb.csv").read_text().splitlines()
    assert len(preds) == 1 + 18 * n_test
    with pytest.raises(SystemExit):  # the test seeds are scored once
        _run(monkeypatch, "--score-test", "--hparams", str(out / "chosen_hparams.json"), *common)
