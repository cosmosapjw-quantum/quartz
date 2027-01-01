from collections import Counter
from itertools import combinations
from math import comb

import pytest

from tools.v13 import jan_conditional as c


def test_exact_histogram():
    labels = [-2, -1, -1, 0, 0, 0, 2, 2]
    for b in range(len(labels) + 1):
        assert c.law(Counter(labels), b) == Counter(map(sum, combinations(labels, b)))


def test_zero_gain_and_infeasible():
    assert c.law({0: 128}, 60) == {0: comb(128, 60)}
    with pytest.raises(ValueError):
        c.law({0: 3}, 4)


def test_exact_cost_partition():
    r = c.compute()
    for methods in r["results"].values():
        for d in methods.values():
            assert abs(d["within"] + d["between"] - d["vs_global"]) < 1e-13
            assert 0 <= d["tail"] <= 1
        assert methods["long"]["tail"] == 1
        assert methods["short"]["within"] == 0
        assert methods["rank"]["between"] == 0
