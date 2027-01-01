from itertools import product

import pytest

from tools.v13 import online_feedback as f


def test_expectations():
    for a, b, c, d in product(range(3), repeat=4):
        h, k = a - b, c - d
        s = a + c
        assert (2 * s - h - k) ** 2 - (h + k) ** 2 == 4 * s * (b + d) >= 0
        for baseline in (0, s):
            x, y = f.signal(0, a + d, baseline), f.signal(1, b + c, baseline)
            assert x + y == 2 * (h - k)
            assert (x - y) ** 2 == 4 * (2 * (s - baseline) - h - k) ** 2


@pytest.mark.parametrize("args", [(2, 0, 0), (1, 5, 4), (0, 0, -1)])
def test_bounds(args):
    with pytest.raises(ValueError):
        f.signal(*args)
