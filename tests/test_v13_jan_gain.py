import numpy as np
import pytest

from tools.v13 import jan_gain as g


def test_split_no_sibling_leak():
    for lane in g.v.LANES:
        train, test = g.split(g.family(lane))
        assert lane in test
        assert set(train).isdisjoint(test)
        assert set(train) | set(test) == set(g.v.LANES)
    assert set(g.split("othello")[1]) == {"othello6", "othello8"}
    with pytest.raises(ValueError):
        g.split("othello6")


def test_features_ignore_targets_and_identity():
    row = dict(moves=[4], legal=[1, 2], values=[1, -1])
    pre = dict(
        chosen_idx=1, visit_probs=[[1, 0.75], [2, 0.25]], root_value=0.0, sims_total=32
    )
    x = g.features(row, pre)
    assert np.array_equal(x.reshape(28, 4).sum(axis=1), np.ones(28))
    hostile = dict(row, values=[-1, 1], moves=[999], lane="other", long=42)
    assert np.array_equal(x, g.features(hostile, dict(pre, rtt_ns=12)))


def test_probability_and_empty_cell():
    row = np.eye(4)[np.zeros(28, dtype=int)].reshape(-1)
    x = np.stack([row, row])
    p, u = g.kt(x, np.array([True, False]), np.array([-2, 0]))
    assert np.allclose(p, 0.5)
    assert np.allclose(u, -row / 3.5)
    s = g.scores(x, p, u, np.array([0.0, 1.0]), -1.0, -1.0)
    assert np.allclose(s["centered"], [-0.5, 0.0])
    with pytest.raises(ValueError):
        g.kt(x, np.array([True, False]), np.array([-2, 1]))


def test_strict_zero_and_paid_early_exit():
    data = dict(y=np.array([-1, 1]), regret=2, sims=80)
    scores = {k: np.array([0.0, 1.0]) for k in g.METHODS[2:]}
    out = g.stats(data, scores)
    assert out["short"] == dict(bought=0, regret=2, sims=80)
    assert out["long"] == dict(bought=2, regret=2, sims=336)
    assert out["centered"]["bought"] == 1
    assert out["centered"]["sims"] == 208
    assert out["centered"]["regret"] == 1
    scores["raw"][0] = np.nan
    with pytest.raises(ValueError):
        g.stats(data, scores)
