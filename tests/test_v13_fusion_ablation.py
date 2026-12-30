import numpy as np
import pytest
from tools.v13.fusion_ablation import run, MODES


@pytest.mark.parametrize("mode", MODES)
def test_selection_and_delay(mode):
    # The log contains both labels, but only the selected one may be revealed.
    rng = np.random.default_rng(4)
    p = rng.uniform(0.01, 0.99, size=(32, 2, 28))
    mu = rng.uniform(-1, 1, size=p.shape)
    y = rng.integers(2, size=(32, 2))
    a, w = run(p, mu, y, mode)
    other = y.copy()
    other[np.arange(32), 1 - a] ^= 1
    b, z = run(p, mu, other, mode)
    assert np.array_equal(a, b) and np.array_equal(w, z)
    y[0, a[0]] ^= 1
    _, z = run(p, mu, y, mode)
    assert np.array_equal(w[:2], z[:2])
    assert np.array_equal(w[2], z[2]) == (mode == "uniform")
    if mode == "reopen":
        assert np.all(w[2] >= 1 / 56)
