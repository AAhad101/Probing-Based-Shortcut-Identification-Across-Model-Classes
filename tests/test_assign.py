import numpy as np
import pytest

from shortcut_probe.data.assign import assign_anticorrelated, assign_correlated, assign_uniform

C = 10
MAPPING = np.array([3, 7, 0, 9, 1, 5, 2, 8, 6, 4])


@pytest.fixture
def labels():
    # unequal class sizes, like real MNIST
    return np.repeat(np.arange(C), [97, 113, 100, 101, 98, 89, 96, 103, 97, 100])


@pytest.mark.parametrize("rho", [0.0, 0.1, 0.5, 0.8, 0.95, 0.99, 1.0])
def test_correlated_exact_counts(labels, rho):
    cue = assign_correlated(labels, MAPPING, rho, C, np.random.default_rng(0))
    for y in range(C):
        cy = cue[labels == y]
        n = len(cy)
        assert (cy == MAPPING[y]).sum() == int(np.floor(rho * n + 0.5))
        others = np.bincount(cy[cy != MAPPING[y]], minlength=C)
        others = np.delete(others, MAPPING[y])
        if others.sum():
            assert others.max() - others.min() <= 1


def test_uniform_rho_equals_uniform(labels):
    cue = assign_correlated(labels, MAPPING, 1 / C, C, np.random.default_rng(0))
    for y in range(C):
        counts = np.bincount(cue[labels == y], minlength=C)
        assert counts.max() - counts.min() <= 2


def test_uniform_balanced(labels):
    cue = assign_uniform(labels, C, np.random.default_rng(0))
    for y in range(C):
        counts = np.bincount(cue[labels == y], minlength=C)
        assert counts.max() - counts.min() <= 1


def test_anticorrelated_never_matches(labels):
    cue = assign_anticorrelated(labels, MAPPING, C, np.random.default_rng(0))
    assert not np.any(cue == MAPPING[labels])


def test_positions_are_shuffled(labels):
    cue = assign_correlated(labels, MAPPING, 0.5, C, np.random.default_rng(0))
    first = cue[labels == 0]
    # matching cues are not all packed at the start of the class
    assert not np.all(first[: len(first) // 2] == MAPPING[0])


def test_invalid_rho(labels):
    with pytest.raises(ValueError):
        assign_correlated(labels, MAPPING, 1.5, C, np.random.default_rng(0))
