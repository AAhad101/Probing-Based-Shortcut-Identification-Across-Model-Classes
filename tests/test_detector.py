import numpy as np
import pytest

from shortcut_probe.detector import evaluate_detector
from shortcut_probe.probes import (PROBE_KINDS, extract_descriptors, featurize, find_runs, load_descriptors,
                                   make_probe_sets, make_probes, save_descriptors)
from shortcut_probe.zoo import ModelSpec, launch
from shortcut_probe.zoo.zoo import ZOO_RHOS, zoo_specs
from tests.conftest import make_builder, make_cfg

PAIRED = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))


@pytest.fixture(scope="module")
def builder():
    return make_builder(make_cfg(classes=PAIRED))


def test_zoo_specs_cross_seeds_and_mappings():
    specs = zoo_specs(seeds=(0, 1, 2, 3))
    assert len(specs) == 960 and len({s.id for s in specs}) == 960
    for seed in range(4):
        assert {s.mapping_id for s in specs if s.seed == seed} == {0, 1, 2, 3}
    assert {s.rho for s in specs} == set(ZOO_RHOS) | {1.0}
    assert len(zoo_specs()) == 4800


@pytest.mark.parametrize("family", ["colour", "lsb"])
def test_probe_sets(builder, family):
    sets = make_probe_sets(family, 10, builder)
    assert set(sets) == set(PROBE_KINDS)
    for x in sets.values():
        assert x.shape == (10, 28, 28, 3) and x.dtype == np.uint8
    again = make_probe_sets(family, 10, builder)
    assert all(np.array_equal(sets[k], again[k]) for k in sets)
    assert not np.array_equal(make_probes("noise", family, 10, builder, seed=1), sets["noise"])
    if family == "lsb":
        cue = np.arange(10) % 5
        assert np.array_equal(sets["cued"] & 1, builder.lsb_patterns[cue])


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


@pytest.mark.parametrize("head", ["lr", "mlp"])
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
    assert logp["cued"].shape == (8, 6, 5) and np.all(np.isfinite(logp["noise"]))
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


@pytest.mark.parametrize("head", ["lr", "mlp"])
def test_chosen_hparams_are_reported(head):
    meta = _synthetic_meta()
    rng = np.random.default_rng(3)
    x = rng.normal(size=(len(meta["seed"]), 10))
    x[:, 0] += 20 * meta["reliance"]
    res = evaluate_detector(x, meta, head)
    for task in ("mapping", "reliance"):
        assert len(res["chosen_hparams"][task]) == 4  # one per outer fold
    keys = set(res["chosen_hparams"]["reliance"][0])
    assert keys == ({"alpha"} if head == "lr" else {"alpha", "hidden_layer_sizes"})


def test_near_constant_features_do_not_explode():
    meta = _synthetic_meta()
    rng = np.random.default_rng(4)
    x = rng.normal(size=(len(meta["seed"]), 6))
    x[:, 0] = 1e-30 * rng.random(len(x))  # e.g. entropies of very confident models
    x[:, 1] += 20 * meta["reliance"]
    res = evaluate_detector(x, meta, "lr")
    assert res["reliance"]["r2"] > 0.5 and np.abs(res["predictions"]["reliance"]).max() < 5
