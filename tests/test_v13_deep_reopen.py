from itertools import product
import numpy as np
import pytest
from tools.v13.deep_reopen import transition, allocate, MODES


def test_beta_marginal_matches_paths():
    # P(no change in two draws) and P(two changes) are 3/8 each.
    w = np.zeros((1, 2, 28))
    w[0, 0, 0] = 1
    after = transition(transition(w, "toggle"), "toggle")
    assert np.allclose(after.sum((1, 2)), [0.375, 0.25, 0.375])
    assert after[:, 1].sum() == pytest.approx(0.25)
    with pytest.raises(ValueError):
        transition(w, "other")
    for path in product([0, 1], repeat=4):
        z = w.copy()
        for j in path:
            z = transition(z, "toggle")
            z[:, 1 - j] = 0
        k = sum(a != b for a, b in zip((0,) + path, path))
        import math

        expected = (
            math.gamma(k + 0.5) * math.gamma(4 - k + 0.5) / math.pi / math.factorial(4)
        )
        assert z.sum() == pytest.approx(expected)


@pytest.mark.parametrize("mode", MODES)
def test_delayed_selected_only(mode):
    rng = np.random.default_rng(20261230)
    q = rng.uniform(0.01, 0.99, (19, 2, 2, 28))
    g = rng.normal(size=q.shape)
    y = rng.integers(2, size=(19, 2))
    j, p, h = allocate(q, g, y, mode)
    yc = y.copy()
    yc[np.arange(len(y)), 1 - j] ^= 1
    j2, p2, h2 = allocate(q, g, yc, mode)
    assert np.array_equal(j, j2) and np.array_equal(p, p2) and np.array_equal(h, h2)
    y[0, j[0]] ^= 1
    assert np.array_equal(p[:2], allocate(q, g, y, mode)[1][:2])
