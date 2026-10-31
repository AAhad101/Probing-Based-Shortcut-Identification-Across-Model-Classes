import numpy as np
import pytest
from scipy.stats import spearmanr

from shortcut_probe.detector.bootstrap import design_order, interval, replicate_scores, two_stage_indices


def _design(n_cell=6, seeds=(16, 17, 18, 19), rhos=(0.95, 0.99)):
    seed = np.repeat(seeds, n_cell * len(rhos))
    rho = np.tile(np.repeat(rhos, n_cell), len(seeds))
    return seed, rho


def test_indices_keep_the_design_balanced():
    seed, rho = _design()
    idx, blocks = two_stage_indices(seed, rho, 50, np.random.default_rng(0))
    assert idx.shape == (50, len(seed))
    for r, s in blocks.items():
        assert np.all(rho[idx[:, s]] == r)  # each block holds one rho level
    # each replicate draws whole seeds: every block of 6 columns comes from one seed
    cells = idx[:, blocks[0.95]].reshape(50, 4, 6)
    assert np.all(seed[cells] == seed[cells][:, :, :1])
    assert len({tuple(sorted(set(seed[row]))) for row in idx}) > 1  # seeds are resampled


def test_unbalanced_design_is_rejected():
    seed, rho = _design()
    with pytest.raises(ValueError):
        two_stage_indices(seed[1:], rho[1:], 5, np.random.default_rng(0))


def test_point_estimates_match_direct_metrics():
    seed, rho = _design()
    rng = np.random.default_rng(1)
    rel = rng.uniform(0, 0.8, len(seed))
    pred = rel + rng.normal(0, 0.1, len(seed))
    m_true, m_pred = rng.integers(0, 4, len(seed)), rng.integers(0, 4, len(seed))
    idx, blocks = design_order(seed, rho)
    s = replicate_scores(idx, blocks, m_true, m_pred, rel, pred)
    assert s["mapping_acc"][0] == pytest.approx((m_true == m_pred).mean())
    assert s["reliance_spearman"][0] == pytest.approx(spearmanr(rel, pred).statistic)
    within = np.mean([spearmanr(rel[rho == r], pred[rho == r]).statistic for r in (0.95, 0.99)])
    assert s["reliance_within_rho"][0] == pytest.approx(within)


def test_intervals_cover_the_estimate_and_paired_differences_vanish():
    seed, rho = _design(n_cell=10)
    rng = np.random.default_rng(2)
    rel = rng.uniform(0, 0.8, len(seed))
    pred = rel + rng.normal(0, 0.15, len(seed))
    m = rng.integers(0, 4, len(seed))
    idx, blocks = two_stage_indices(seed, rho, 300, np.random.default_rng(3))
    a = replicate_scores(idx, blocks, m, m, rel, pred)
    b = replicate_scores(idx, blocks, m, m, rel, pred)
    lo, hi = interval(a["reliance_spearman"])
    assert lo < spearmanr(rel, pred).statistic < hi
    assert np.all(a["mapping_acc"] == 1.0)
    assert interval(a["reliance_within_rho"] - b["reliance_within_rho"]) == (0.0, 0.0)  # same replicates
