import itertools
import math
import pytest
from tools.v13 import dev_boundary as b, dev_cost as c


def test_boundary_at_one_ns():
    a = b.NET // 2
    assert b.boundary_score([a, a] + [1] * 6) == 0
    assert b.boundary_score([a, a + 1] + [1] * 6) == 1
    assert c.prefix([a, a + 1] + [1] * 6, 1) == 1
    assert b.boundary_score([b.NET + 1] + [1] * 7) == 0


def test_infinite_before_nineteen():
    assert b.calibrate([[1] * 8] * 18) == math.inf
    assert b.calibrate([[1] * 8] * 19) == 0
    with pytest.raises(ValueError):
        b.boundary_score([1] * 7)


def test_implication_and_monotonicity():
    for row in itertools.product([1, b.NET // 3, b.NET // 2 + 1], repeat=8):
        q = b.boundary_score(row)
        assert 0 <= q <= c.innovation(row)
        n = c.prefix(row, q)
        assert sum(row[:n]) <= b.NET
        assert c.prefix(row, c.innovation(row)) <= n <= c.prefix(row, 0)


def test_does_not_certify_full_trajectory():
    row = [1, 900_000] + [1] * 6
    assert b.boundary_score(row) == 0 < c.innovation(row)
    assert c.prefix(row, 0) == 8
