import numpy as np
import pytest

from shortcut_probe.detector import HEADS, evaluate_detector, mlp_multitask, rf_classifier
from shortcut_probe.probes import (extract_descriptors, featurize, find_runs, kinds_for, load_descriptors,
                                   make_probe_sets, save_descriptors)
from shortcut_probe.zoo import ModelSpec, launch
from shortcut_probe.zoo.zoo import ZOO_RHOS, zoo_specs
from tests.conftest import make_builder, make_cfg

PAIRED = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))


@pytest.fixture(scope="module")
def builder():
    return make_builder(make_cfg(classes=PAIRED))


@pytest.fixture(autouse=True)
def small_grids(monkeypatch):
    """Keep the forest and multi-task grids small so the tests stay fast."""
    monkeypatch.setattr(rf_classifier, "N_TREES", 30)
    monkeypatch.setattr(rf_classifier, "GRID", {"max_features": ["sqrt"], "min_samples_leaf": [1, 5]})
    monkeypatch.setattr("shortcut_probe.detector.rf_regressor.GRID", rf_classifier.GRID)
    monkeypatch.setattr(mlp_multitask, "GRID", {"hidden": [32], "weight_decay": [1e-3, 1e-1], "lam": [1.0]})
    monkeypatch.setattr(mlp_multitask, "MAX_EPOCHS", 150)


def test_zoo_specs_cross_seeds_and_mappings():
    specs = zoo_specs(seeds=(0, 1, 2, 3))
    assert len(specs) == 960 and len({s.id for s in specs}) == 960
    for seed in range(4):
        assert {s.mapping_id for s in specs if s.seed == seed} == {0, 1, 2, 3}
    assert {s.rho for s in specs} == set(ZOO_RHOS) | {1.0}
    assert len(zoo_specs()) == 4800


def test_featurize_variants():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(6, 4, 5))
    logp = logits - np.log(np.exp(logits).sum(2, keepdims=True))
    assert featurize(logp, "logp").shape == (6, 20)
    assert featurize(logp, "entropy").shape == (6, 4) and np.all(featurize(logp, "entropy") >= 0)
    centred = featurize(logp, "centred")
    assert np.allclose(centred, featurize(logits, "centred"))  # centred log-probs == centred logits
    with pytest.raises(ValueError):
        featurize(logp, "probs")


def _synthetic_meta(n_per=40, seeds=(0, 1, 2, 3)):
    rng = np.random.default_rng(0)
    rows = [(m, s) for s in seeds for m in range(4) for _ in range(n_per // 4)]
    mapping = np.array([m for m, _ in rows])
    seed = np.array([s for _, s in rows])
    rho = rng.choice([0.95, 0.99], size=len(rows))
    reliance = rng.uniform(0, 0.8, size=len(rows))
    kind = rng.choice(["cnn", "lr"], size=len(rows))
    return {"mapping_id": mapping, "seed": seed, "rho": rho, "reliance": reliance, "kind": kind}


@pytest.mark.parametrize("head", HEADS)
def test_detector_finds_planted_signal(head):
    meta = _synthetic_meta()
    rng = np.random.default_rng(1)
    x = rng.normal(size=(len(meta["seed"]), 20))
    x[:, :4] += 6 * np.eye(4)[meta["mapping_id"]]  # mapping signal
    x[:, 4] += 20 * meta["reliance"]  # reliance signal
    res = evaluate_detector(x, meta, head)
    assert res["mapping"]["acc"] > 0.8 and res["reliance"]["spearman"] > 0.8
    assert set(res["mapping"]["acc_by_kind"]) == {"cnn", "lr"}
    assert len(res["predictions"]["mapping"]) == len(x)


def test_detector_on_noise_is_near_chance():
    meta = _synthetic_meta(n_per=80)
    x = np.random.default_rng(2).normal(size=(len(meta["seed"]), 20))
    res = evaluate_detector(x, meta, "lr")
    assert res["mapping"]["acc"] < 0.45 and abs(res["reliance"]["spearman"]) < 0.3


def test_end_to_end_tiny_zoo(builder, tmp_path):
    specs = [ModelSpec("lsb", "lr", m, 0.95, s, overrides={"max_iter": 50}, tag="fast")
             for s in (0, 1) for m in (0, 1, 2, 3)]
    assert launch(specs, tmp_path / "zoo", inline=True, builder=builder) == {"ok": 8}
    runs = find_runs(tmp_path / "zoo")
    probes = make_probe_sets("lsb", 6, builder)
    logp, meta = extract_descriptors(runs, probes, verbose=False)
    assert list(logp) == kinds_for("lsb")
    assert logp["cued"].shape == (8, 6, 5) and all(np.isfinite(v).all() for v in logp.values())
    assert sorted(meta["mapping_id"].tolist()) == [0, 0, 1, 1, 2, 2, 3, 3]

    save_descriptors(tmp_path / "d.npz", logp, meta, {"k": 6, "probe_seed": 0})
    logp2, meta2, info = load_descriptors(tmp_path / "d.npz")
    assert info["k"] == 6 and np.array_equal(logp2["mnist"], logp["mnist"])
    assert list(meta2["id"]) == list(meta["id"])

    x = featurize(logp["cued"], "logp")
    res = evaluate_detector(x, meta, "lr")  # 2 seeds -> 2 folds
    assert 0.0 <= res["mapping"]["acc"] <= 1.0


def test_inner_splits_grouped_and_fallbacks():
    from shortcut_probe.detector import inner_splits

    x = np.zeros((12, 3))
    y = np.tile([0, 1, 2, 3], 3)
    groups = np.repeat([0, 1, 2], 4)
    splits = inner_splits(x, y, groups, "mapping")
    assert len(splits) == 3  # leave-one-seed-out inside the training fold
    for train, test in splits:
        assert len(np.unique(groups[test])) == 1 and not set(groups[train]) & set(groups[test])
    one_seed = np.zeros(12, int)
    assert len(inner_splits(x, y, one_seed, "mapping")) == 3  # stratified k-fold fallback
    assert inner_splits(x[:4], y[:4], one_seed[:4], "mapping") is None  # 1 example per class: no tuning
    assert len(inner_splits(x[:4], y[:4].astype(float), one_seed[:4], "reliance")) == 3


EXPECTED_HPARAMS = {"lr": ({"C"}, {"alpha"}), "mlp": ({"alpha", "hidden_layer_sizes"},) * 2,
                   "rf": ({"max_features", "min_samples_leaf"},) * 2, "mtl": ({"hidden", "weight_decay", "lam"},) * 2}


@pytest.mark.parametrize("head", HEADS)
def test_chosen_hparams_are_reported(head):
    meta = _synthetic_meta()
    rng = np.random.default_rng(3)
    x = rng.normal(size=(len(meta["seed"]), 10))
    x[:, 0] += 20 * meta["reliance"]
    res = evaluate_detector(x, meta, head)
    for task in ("mapping", "reliance"):
        assert len(res["chosen_hparams"][task]) == 4  # one per outer fold
    assert set(res["chosen_hparams"]["mapping"][0]) == EXPECTED_HPARAMS[head][0]
    assert set(res["chosen_hparams"]["reliance"][0]) == EXPECTED_HPARAMS[head][1]


def test_heads_have_one_module_per_model():
    from shortcut_probe.detector import JOINT, SEPARATE

    modules = [m for pair in SEPARATE.values() for m in pair.values()] + list(JOINT.values())
    assert len({m.__name__ for m in modules}) == 7
    for head, pair in SEPARATE.items():
        assert pair["mapping"].TASK == "mapping" and pair["reliance"].TASK == "reliance"
    with pytest.raises(ValueError):
        evaluate_detector(np.zeros((4, 2)), _synthetic_meta(), "svm")


def test_multitask_mlp_learns_both_outputs():
    rng = np.random.default_rng(5)
    y_map = np.repeat(np.arange(4), 30)
    y_rel = rng.uniform(0, 0.8, size=len(y_map))
    x = rng.normal(size=(len(y_map), 8))
    x[:, :4] += 4 * np.eye(4)[y_map]
    x[:, 4] += 10 * y_rel
    model = mlp_multitask.MultiTaskMLP(hidden=32, seed=0).fit(x, y_map, y_rel)
    p_map, p_rel = model.predict(x)
    assert p_map.dtype == y_map.dtype and (p_map == y_map).mean() > 0.9
    assert np.corrcoef(p_rel, y_rel)[0, 1] > 0.9
    again = mlp_multitask.MultiTaskMLP(hidden=32, seed=0).fit(x, y_map, y_rel).predict(x)
    assert np.array_equal(again[1], p_rel)  # seeded: reproducible


def test_reliance_heads_tune_on_spearman():
    from shortcut_probe.detector import SEPARATE
    from shortcut_probe.detector.common import SPEARMAN_SCORER, spearman_score

    y = np.array([0.1, 0.4, 0.7, 0.2])
    assert spearman_score(y, y ** 3) == pytest.approx(1.0)  # order right, values wrong: still perfect
    assert spearman_score(y, np.full(4, 0.3)) == 0.0  # constant predictions: no ranking
    folds = [(np.arange(20), np.arange(20, 30))]
    for head in SEPARATE:
        model = SEPARATE[head]["reliance"].build(0, cv=folds)
        search = model.regressor if head == "mlp" else model if head == "rf" else model[-1]
        assert search.scoring is SPEARMAN_SCORER


def test_inner_splits_max_splits():
    from shortcut_probe.detector import inner_splits

    x = np.zeros((40, 2))
    y = np.tile([0, 1, 2, 3], 10)
    groups = np.repeat(np.arange(10), 4)
    splits = inner_splits(x, y, groups, "mapping", max_splits=4)
    assert len(splits) == 4
    for train, test in splits:
        assert not set(groups[train]) & set(groups[test])


def test_near_constant_features_do_not_explode():
    meta = _synthetic_meta()
    rng = np.random.default_rng(4)
    x = rng.normal(size=(len(meta["seed"]), 6))
    x[:, 0] = 1e-30 * rng.random(len(x))  # e.g. entropies of very confident models
    x[:, 1] += 20 * meta["reliance"]
    res = evaluate_detector(x, meta, "lr")
    assert res["reliance"]["r2"] > 0.5 and np.abs(res["predictions"]["reliance"]).max() < 5
