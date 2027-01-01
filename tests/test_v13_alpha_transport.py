from itertools import product
from fractions import Fraction as F
import pytest
from tools.v13 import alpha_transport as a


def test_all():
    valid = [(lo, hi) for lo in (-1, 0, 1) for hi in range(lo, 2)]
    for cells in product(valid, repeat=3):
        bounds = [[i, *b] for i, b in enumerate(cells)]
        p = {0: F(1, 6), 1: F(1, 3), 2: F(1, 2)}
        q, gain = a.transport(p, bounds)
        assert sum(q.values()) == 1 and min(q.values()) >= 0
        for y in product(*(range(lo, hi + 1) for lo, hi in cells)):
            assert sum((q[i] - p[i]) * y[i] for i in range(3)) >= gain >= 0


def test_tie():
    assert a.transport({0: 1}, [[0, -1, -1], [1, 0, 0], [2, 0, 1]]) == (
        {0: 0, 1: F(1, 2), 2: F(1, 2)},
        1,
    )
    assert a.transport({1: 1}, [[0, -1, -1], [1, -1, -1]]) == ({0: 0, 1: 1}, 0)
    assert a.example()["conditional_gain"] < 0


@pytest.mark.parametrize(
    "p,b",
    [
        ({0: 2}, [[0, -1, 1]]),
        ({0: -1, 1: 2}, [[0, 1, 1], [1, 1, 1]]),
        ({0: 1}, [[0, 1, 0]]),
        ({0: 1}, [[0, 0, 1], [0, 0, 1]]),
        ({1: 1}, [[0, 1, 1]]),
    ],
)
def test_bad(p, b):
    with pytest.raises(ValueError):
        a.transport(p, b)
