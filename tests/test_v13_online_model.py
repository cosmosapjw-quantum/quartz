import numpy as np
import pytest
from tools.v13 import online_model as m


def test_zeros_and_bound():
    x = np.eye(4)[np.zeros((3, 28), dtype=int)].reshape(3, 112)
    q = np.array([0.0, 0.5, 1.0])
    assert np.all(m.head(np.zeros((3, 112)), x, q) == 0)
    assert np.allclose(m.head(np.full((3, 112), 1e3), x, q), 2)
    with pytest.raises(ValueError):
        m.head(np.zeros((3, 112)), 2 * x, q)


def test_fold():
    for lane in m.c.LANES:
        train, test = m.g.split(m.g.family(lane))
        assert lane in test and lane not in train
        assert not set(map(m.g.family, train)) & set(map(m.g.family, test))
