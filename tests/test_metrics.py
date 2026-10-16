import numpy as np
import pytest

from shortcut_probe.eval import cue_only_metrics, evaluate
from tests.conftest import make_builder, make_cfg

PAIRED = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))


@pytest.fixture(scope="module")
def builder():
    return make_builder(make_cfg(classes=PAIRED))


def _log_onehot(pred: np.ndarray, num_classes: int) -> np.ndarray:
    p = np.full((len(pred), num_classes), 1e-6)
    p[np.arange(len(pred)), pred] = 1.0
    return np.log(p / p.sum(1, keepdims=True)).astype(np.float32)


class LSBReader:
    """A perfect shortcut model: decodes the LSB pattern, predicts the class the cue points to."""

    def __init__(self, builder, mapping):
        self.patterns = builder.lsb_patterns.reshape(len(builder.lsb_patterns), -1)
        self.inverse = np.argsort(mapping)

    def predict_log_proba(self, x):
        bits = (x & 1).reshape(len(x), -1)
        cue = (bits[:, None, :] == self.patterns[None]).mean(-1).argmax(1)
        return _log_onehot(self.inverse[cue], len(self.inverse))

    def predict(self, x):
        return self.predict_log_proba(x).argmax(1)


class LabelOracle:
    """A model that always knows the true label (never uses the cue)."""

    def __init__(self, splits):
        self.lookup = {x.tobytes(): y for d in splits for x, y in zip(d.x, d.y)}

    def predict_log_proba(self, x):
        return _log_onehot(np.array([self.lookup[xi.tobytes()] for xi in x]), 5)


def test_shortcut_model_metrics(builder):
    splits = builder.make_splits("lsb", 1, 0.8, seed=0, splits=("test_a", "test_b", "test_c"))
    m = evaluate(LSBReader(builder, builder.mappings[1]), splits)
    assert m["acc_a"] == pytest.approx(splits["test_a"].cue_matches.mean())
    assert m["acc_b"] == pytest.approx(splits["test_b"].cue_matches.mean())
    assert m["acc_c"] == 0.0 and m["cue_follow_c"] == 1.0
    assert m["reliance"] == pytest.approx(m["acc_a"] - m["acc_b"]) and m["reliance"] > 0.4
    assert m["acc_b_match"] == 1.0 and m["acc_b_mismatch"] == 0.0 and m["cue_gap_b"] == 1.0
    assert len(m["per_class_acc_b"]) == 5


def test_label_model_metrics(builder):
    splits = builder.make_splits("lsb", 1, 0.8, seed=0, splits=("test_a", "test_b", "test_c"))
    m = evaluate(LabelOracle(splits.values()), splits)
    assert m["acc_a"] == m["acc_b"] == m["acc_c"] == 1.0
    assert m["reliance"] == 0.0 and m["cue_follow_c"] == 0.0 and m["cue_gap_b"] == 0.0
    assert m["nll_b"] < 1e-3


def test_partial_splits(builder):
    splits = builder.make_splits("lsb", 0, 0.9, seed=0, splits=("test_b",))
    m = evaluate(LSBReader(builder, builder.mappings[0]), splits)
    assert "acc_b" in m and "reliance" not in m and "acc_a" not in m


def test_cue_only_metrics_for_shortcut_model(builder):
    d = builder.make_cue_only_split("lsb", 2, seed=0, split="test_a")
    m = cue_only_metrics(LSBReader(builder, builder.mappings[2]), d, builder)
    assert m["cue_only_acc"] == 1.0 and m["follows_swapped_cue"] == 1.0
    assert set(m) == {"cue_only_acc", "cue_removed_acc", "follows_swapped_cue"}
