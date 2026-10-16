import numpy as np
import pytest

from shortcut_probe.data.build import FAMILIES, SPLITS
from shortcut_probe.data.cues import gray_to_rgb
from tests.conftest import make_builder, make_cfg


@pytest.mark.parametrize("family", FAMILIES)
def test_all_splits_shapes_and_rates(builder, family):
    rho = 0.8
    data = builder.make_splits(family, 1, rho, seed=3)
    assert set(data) == set(SPLITS)
    for split, d in data.items():
        assert d.x.shape == (len(d), 28, 28, 3) and d.x.dtype == np.uint8
        assert d.split == split and d.family == family and d.mapping_id == 1
    for split in ("train", "val", "test_a"):
        d = data[split]
        for y in range(10):
            n = (d.y == y).sum()
            assert d.cue_matches[d.y == y].sum() == int(np.floor(rho * n + 0.5))
    assert not data["test_c"].cue_matches.any()


def test_test_splits_share_images_and_labels(builder):
    data = builder.make_splits("colour", 0, 0.9, seed=0)
    for s in ("test_b", "test_c"):
        assert np.array_equal(data[s].base_idx, data["test_a"].base_idx)
        assert np.array_equal(data[s].y, data["test_a"].y)
    assert not np.array_equal(data["test_a"].cue, data["test_b"].cue)


def test_deterministic_and_seed_sensitive(builder):
    a = builder.make_split("lsb", 2, 0.95, seed=7, split="train")
    b = builder.make_split("lsb", 2, 0.95, seed=7, split="train")
    c = builder.make_split("lsb", 2, 0.95, seed=8, split="train")
    assert np.array_equal(a.x, b.x) and np.array_equal(a.cue, b.cue)
    assert not np.array_equal(a.cue, c.cue)


def test_families_share_cue_assignment(builder):
    col = builder.make_split("colour", 0, 0.9, seed=1, split="train")
    lsb = builder.make_split("lsb", 0, 0.9, seed=1, split="train")
    assert np.array_equal(col.cue, lsb.cue) and np.array_equal(col.y, lsb.y)
    assert not np.array_equal(col.x, lsb.x)


def test_lsb_split_invisible(builder):
    d = builder.make_split("lsb", 0, 0.99, seed=0, split="test_a")
    clean = gray_to_rgb(builder.base_for("test_a").images).astype(int)
    assert np.abs(d.x.astype(int) - clean).max() <= 1


def test_cue_class_inverts_mapping(builder):
    d = builder.make_split("colour", 3, 0.9, seed=0, split="test_c")
    assert np.array_equal(d.mapping[d.cue_class], d.cue)
    assert not np.any(d.cue_class == d.y)


def test_cue_only_split(builder):
    d = builder.make_cue_only_split("colour", 0, seed=0, split="train")
    base = builder.base_for("train")
    assert np.all(d.cue_matches)
    assert np.array_equal(np.sort(d.y), np.sort(base.labels))  # class balance kept
    assert (d.y != base.labels).mean() > 0.5  # labels decoupled from digit shape


def test_grouped_classes():
    cfg = make_cfg(classes=((0, 1), (2, 3), (4, 5), (6, 7), (8, 9)))
    b = make_builder(cfg)
    d = b.make_split("colour", 0, 0.9, seed=0, split="train")
    assert set(np.unique(d.y)) == set(range(5)) and set(np.unique(d.cue)) <= set(range(5))
    assert np.array_equal(d.y, d.digit // 2)


def test_invalid_args(builder):
    with pytest.raises(ValueError):
        builder.make_split("texture", 0, 0.9, 0, "train")
    with pytest.raises(ValueError):
        builder.make_split("colour", 4, 0.9, 0, "train")
    with pytest.raises(ValueError):
        builder.make_split("colour", 0, 0.9, 0, "test")
