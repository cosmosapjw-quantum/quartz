import numpy as np
import pytest
from tools.v13.deep_relations import split, games


def test_joint():
    c = np.eye(5)
    pos, neg = split(c)
    assert np.array_equal(pos, [0, 0, 0, 1, 2])
    assert np.array_equal(neg, [2, 1, 0, 0, 0])
    with pytest.raises(ValueError):
        split(np.ones((1, 5)))
    with pytest.raises(ValueError):
        split(np.array([0.0, 0.0, 1.0, 1.0, -1.0]))


def test_sibling():
    a, b = games("othello")
    assert set(b) == {"othello6", "othello8"}
    assert not set(a) & set(b) and len(a) == 3
