import numpy as np
import pytest
from tools.v13.fusion_observer import online, share, schedule


def test_delay_two():
    x = np.array([[i % 2] * 8 for i in range(10)])
    y = np.array([0, 1] * 5)
    prior = np.full((10, 28), 0.5)
    for k in range(10):
        alt = y.copy()
        alt[k] = 1 - y[k]
        for model in ("direct", "fixed", "reopen", "neural"):
            p = online(x, y, prior, model)[0]
            q = online(x, alt, prior, model)[0]
            assert np.array_equal(p[: k + 2], q[: k + 2])
    assert online(x, y, prior, "direct")[0][2] == 0.25


def test_reentry_and_schedule():
    w = share(np.array([1.0, 0.0]), 3)
    assert np.allclose(w, [0.875, 0.125])
    assert schedule([0.5, 0.5, 0.1, 0.8]) == [0, 3]
    with pytest.raises(ValueError):
        schedule([0.6])


def test_selective_nonrelease():
    x = np.array([[(i >> j) & 1 for j in range(8)] for i in range(20)])
    y = np.array([0, 1, 1, 0] * 5)
    prior = np.random.default_rng(1).uniform(0.1, 0.9, (20, 28))
    for model in ("neural", "fixed", "reopen", "direct", "transport"):
        p, _ = online(x, y, prior, model, True)
        z = y.copy()
        for i in set(range(20)) - set(schedule(p)):
            z[i] = 1 - z[i]
        assert np.array_equal(p, online(x, z, prior, model, True)[0])
        for j in range(20):
            alt = y.copy()
            alt[j] ^= 1
            q = online(x, alt, prior, model, True)[0]
            assert np.array_equal(p[: j + 2], q[: j + 2])


def test_posterior_floor():
    for t in range(1, 60):
        w = share(np.eye(28)[0], t)
        assert abs(w.sum() - 1) < 1e-14
        assert w.min() >= 1 / (28 * (t + 1)) - 1e-16
