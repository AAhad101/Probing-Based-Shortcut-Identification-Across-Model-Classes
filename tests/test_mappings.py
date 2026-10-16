import numpy as np
import pytest

from shortcut_probe.data.mappings import generate_mappings, is_mutually_deranged, load_mappings, save_mappings


@pytest.mark.parametrize("num_classes,num_mappings", [(10, 4), (10, 10), (5, 4), (5, 5)])
def test_mappings_are_mutually_deranged(num_classes, num_mappings):
    m = generate_mappings(num_classes, num_mappings, seed=0)
    assert m.shape == (num_mappings, num_classes)
    assert is_mutually_deranged(m)


def test_too_many_mappings_rejected():
    with pytest.raises(ValueError):
        generate_mappings(5, 6, seed=0)


def test_derangement_check_catches_overlap():
    assert not is_mutually_deranged(np.array([[0, 1, 2], [0, 2, 1]]))
    assert not is_mutually_deranged(np.array([[0, 0, 2], [1, 2, 0]]))


def test_save_load_roundtrip(tmp_path):
    m = generate_mappings(10, 4, seed=0)
    save_mappings(tmp_path / "m.yaml", m, seed=0)
    assert np.array_equal(load_mappings(tmp_path / "m.yaml", 10, 4), m)
    with pytest.raises(ValueError):
        load_mappings(tmp_path / "m.yaml", 10, 5)
