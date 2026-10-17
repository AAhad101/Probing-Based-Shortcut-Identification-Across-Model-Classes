import json

import numpy as np
import pytest
import torch

from shortcut_probe.targets import TARGETS, FeatureStore, load_target, make_target, sample_hparams
from shortcut_probe.targets.classical import colour_histogram, fit_inverse_temperature
from shortcut_probe.targets.interface import check_images
from shortcut_probe.targets.resnet_linear import upsample_nearest
from tests.conftest import make_builder, make_cfg

PAIRED = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))

# Small, fast settings so every target trains in about a second on CPU.
FAST = {
    "cnn": {"width": 8, "n_blocks": 2, "hidden": 32, "max_epochs": 2},
    "mlp": {"depth": 1, "width": 64, "max_epochs": 2},
    "resnet_linear": {"weights": "random", "size": 112, "max_epochs": 3},
    "lr": {"max_iter": 100},
    "svm": {"n_components": 50},
}


@pytest.fixture(scope="module")
def paired_builder():
    return make_builder(make_cfg(classes=PAIRED))


def fast_target(kind, family, seed=0, **kwargs):
    return make_target(kind, family, seed, overrides=FAST[kind], device="cpu", **kwargs)


@pytest.mark.parametrize("kind", list(TARGETS))
@pytest.mark.parametrize("family", ["colour", "lsb"])
def test_sample_hparams_deterministic(kind, family):
    hp = sample_hparams(kind, family, seed=3)
    assert hp == sample_hparams(kind, family, seed=3)
    json.dumps(hp)  # must be storable in meta.json
    assert any(sample_hparams(kind, family, seed=s) != hp for s in range(10))


def test_classical_feature_set_follows_family():
    assert sample_hparams("lr", "colour", 0)["features"] == "hog_colour"
    assert sample_hparams("svm", "lsb", 0)["features"] == "raw"


def test_make_target_validation():
    with pytest.raises(ValueError):
        sample_hparams("transformer", "colour", 0)
    with pytest.raises(ValueError):
        sample_hparams("cnn", "texture", 0)
    t = make_target("lr", "colour", 0, overrides={"C": 0.5})
    assert t.hparams["C"] == 0.5 and t.hparams["features"] == "hog_colour"


@pytest.mark.parametrize("kind", list(TARGETS))
def test_fit_predict_save_load(kind, paired_builder, tmp_path):
    data = paired_builder.make_splits("colour", 1, 0.9, seed=0, splits=("train", "val", "test_a"))
    target = fast_target(kind, "colour")
    stats = target.fit(data["train"], data["val"])
    assert 0.0 <= stats["best_val_acc"] <= 1.0 and stats["num_params"] == target.num_params() > 0

    x = data["test_a"].x
    p = target.predict_proba(x)
    assert p.shape == (len(x), 5) and p.dtype == np.float32
    assert np.all(p >= 0) and np.allclose(p.sum(1), 1, atol=1e-5)
    logp = target.predict_log_proba(x)
    assert np.all(np.isfinite(logp)) and np.allclose(np.exp(logp), p, atol=1e-5)
    noise = np.random.default_rng(0).integers(0, 256, size=(20, 28, 28, 3), dtype=np.uint8)
    assert np.all(np.isfinite(target.predict_log_proba(noise)))  # no -inf on confident OOD inputs

    target.save(tmp_path / "m")
    loaded = load_target(tmp_path / "m", device="cpu")
    assert loaded.kind == kind and loaded.hparams == target.hparams
    assert np.allclose(loaded.predict_proba(x), p, atol=1e-5)


@pytest.mark.parametrize("family,kind", [("colour", "lr"), ("colour", "cnn"), ("lsb", "lr"), ("lsb", "mlp")])
def test_cue_only_is_learnable(family, kind, paired_builder):
    """On cue-only data (labels independent of the digit) only the cue predicts the label."""
    train = paired_builder.make_cue_only_split(family, 0, seed=0, split="train")
    val = paired_builder.make_cue_only_split(family, 0, seed=0, split="val")
    overrides = {**FAST[kind], "max_epochs": 30, "patience": 30} if kind in ("cnn", "mlp") else FAST[kind]
    target = make_target(kind, family, 0, overrides=overrides, device="cpu")
    target.fit(train, val)
    assert (target.predict(val.x) == val.y).mean() > 0.8


def test_colour_histogram_nearly_blind_to_lsb(paired_builder):
    """The histogram part barely moves when only the LSB cue changes. (The HOG part is
    NOT blind: block normalisation blows up the 0/1 noise in flat background blocks.)"""
    a = paired_builder.make_split("lsb", 0, 0.9, seed=0, split="test_a")
    b = paired_builder.make_split("lsb", 0, 0.9, seed=0, split="test_b")
    ha, hb = colour_histogram(a.x, 4), colour_histogram(b.x, 4)
    assert np.abs(ha - hb).max() < 0.05


def test_upsample_nearest_keeps_every_value():
    x = torch.randint(0, 256, (2, 3, 28, 28)).float()
    up = upsample_nearest(x, 112)
    assert up.shape == (2, 3, 112, 112)
    assert torch.equal(up[:, :, ::4, ::4], x) and torch.equal(up[:, :, 3::4, 3::4], x)
    with pytest.raises(ValueError):
        upsample_nearest(x, 100)


def test_colour_histogram_one_colour():
    x = np.zeros((1, 28, 28, 3), np.uint8)
    x[0, 5:10, 5:10] = (230, 25, 75)
    h = colour_histogram(x, bins=4)
    assert h.shape == (1, 64) and h.sum() == pytest.approx(1.0) and (h > 0).sum() == 1


def test_inverse_temperature_sharpens_confident_scores():
    y = np.arange(100) % 5
    scores = np.eye(5)[y] * 0.1  # always correct but small margins
    assert fit_inverse_temperature(scores, y) > 10


def test_check_images():
    check_images(np.zeros((2, 28, 28, 3), np.uint8))
    with pytest.raises(ValueError):
        check_images(np.zeros((2, 28, 28, 3), np.float32))
    with pytest.raises(ValueError):
        check_images(np.zeros((2, 28, 28), np.uint8))


def test_feature_store_caches_and_persists(paired_builder, tmp_path):
    calls = []

    def extract(x):
        calls.append(len(x))
        return x.reshape(len(x), -1)[:, :4].astype(np.float32)

    a = paired_builder.make_split("colour", 0, 0.9, seed=0, split="test_a")
    b = paired_builder.make_split("colour", 0, 0.9, seed=0, split="test_b")
    store = FeatureStore(tmp_path)
    assert np.array_equal(store.get("f", extract, a), extract(a.x))
    calls.clear()
    store.get("f", extract, a)
    assert calls == []  # fully cached
    fb = store.get("f", extract, b)  # same images, different cues: only new (image, cue) pairs
    assert calls == [int((a.cue != b.cue).sum())]
    assert np.array_equal(fb, extract(b.x))

    calls.clear()
    fresh = FeatureStore(tmp_path)  # reloads from disk
    assert np.array_equal(fresh.get("f", extract, b), fb) and calls == []
