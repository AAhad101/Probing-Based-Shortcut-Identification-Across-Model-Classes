import numpy as np
import pytest

from shortcut_probe.data.cues import apply_colour, apply_lsb, gray_to_rgb, make_lsb_patterns
from tests.conftest import PALETTE, fake_images


@pytest.fixture
def images():
    return fake_images(50, np.random.default_rng(0))


@pytest.mark.parametrize("kind", ["random", "stripes"])
def test_lsb_patterns_binary_and_distinct(kind):
    pats = make_lsb_patterns(10, kind, seed=0)
    assert pats.shape == (10, 28, 28, 3) and pats.dtype == np.uint8
    assert set(np.unique(pats)) <= {0, 1}
    assert len(np.unique(pats.reshape(10, -1), axis=0)) == 10


def test_lsb_patterns_deterministic():
    assert np.array_equal(make_lsb_patterns(10, "random", 0), make_lsb_patterns(10, "random", 0))
    assert not np.array_equal(make_lsb_patterns(10, "random", 0), make_lsb_patterns(10, "random", 1))


def test_lsb_changes_at_most_one_and_encodes_pattern(images):
    pats = make_lsb_patterns(10, "random", 0)
    cue = np.arange(50) % 10
    x = apply_lsb(images, cue, pats)
    assert x.dtype == np.uint8 and x.shape == (50, 28, 28, 3)
    assert np.abs(x.astype(int) - gray_to_rgb(images).astype(int)).max() <= 1
    assert np.array_equal(x & 1, pats[cue])
    assert np.array_equal(x & 0xFE, gray_to_rgb(images) & 0xFE)


def test_colour_foreground(images):
    cue = np.arange(50) % 10
    x = apply_colour(images, cue, np.array(PALETTE), "foreground")
    assert x.dtype == np.uint8 and x.shape == (50, 28, 28, 3)
    assert np.all(x[images == 0] == 0)  # background stays black
    full = np.full((1, 28, 28), 255, np.uint8)
    for k in range(10):
        assert np.array_equal(apply_colour(full, np.array([k]), np.array(PALETTE), "foreground")[0, 0, 0], PALETTE[k])


def test_colour_background(images):
    cue = np.arange(50) % 10
    x = apply_colour(images, cue, np.array(PALETTE), "background")
    for i in range(50):
        bg = images[i] == 0
        assert np.all(x[i][bg] == PALETTE[cue[i]])
        assert np.array_equal(x[i][~bg], gray_to_rgb(images[i])[~bg])
