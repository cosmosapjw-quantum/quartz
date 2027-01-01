import json
from pathlib import Path
from fractions import Fraction
import itertools
import math
import numpy as np
import pytest
from tools.v13 import jan_rank as j


def test_rank_projection():
    for t in range(1, 9):
        x = [-2, 0, 0, 1]
        ordered = [sorted(a) for a in itertools.product(x, repeat=t)]
        ref = np.mean(ordered, axis=0)
        assert np.allclose(j.ordered(x, t), ref, rtol=0, atol=1e-13)
        assert np.all(np.diff(j.ordered(x, t)) >= -1e-14)


def test_dp_and_boundaries():
    x = [-1, 0, 0, 2]
    n = 6
    cut, q, value = j.boundaries(x, n)
    # Explicit independent backward recursion in rationals for all t and b.
    future = [Fraction(0)]
    for t in range(n, 0, -1):
        masses = [
            sum(Fraction(sorted(a)[r], 4**t) for a in itertools.product(x, repeat=t))
            for r in range(t)
        ]
        m = n - t + 1
        prev = future
        future = [Fraction(0)]
        for b in range(1, m):
            assert math.isclose(cut[m, b], float(prev[b] - prev[b - 1]), abs_tol=1e-13)
            future.append(sum(max(prev[b], s + prev[b - 1]) for s in masses) / t)
        future.append(prev[-1] + sum(masses) / t)
    assert np.isclose(value, float(future[n // 2]))
    assert not j.buy(1, 0, 0, cut) and j.buy(1, 1, 0, cut)


def test_order_invariance():
    s = [1, 1, 4, 1, 3, 5, 2, 2]
    assert j.ranks(s) == j.ranks([x**3 + 2 for x in s])
    assert j.ranks(s)[0] == 1
    with pytest.raises(ValueError):
        j.ranks([0, np.nan])


def test_policy():
    cal = json.loads((Path(j.__file__).with_name("jan_ttt.json")).read_text())["rows"]
    for name in j.MODES:
        a = j.Allocator(name, 8, cal)
        m = dict(
            moves=[1],
            legal=[0, 1],
            short=dict(
                chosen_idx=1,
                visit_probs=[[0, 0.3], [1, 0.7]],
                root_value=0.3,
                sims_total=32,
            ),
        )
        with pytest.raises(ValueError):
            a.decide(dict(m, long={}))
        with pytest.raises(ValueError):
            a.decide(dict(m, values=[1, 0]))
        flags = []
        for i in range(8):
            w = a.decide(m)
            if i < 4 or name in ("alternate", "gap", "static"):
                assert w["observed"] == 0
            a.finish(w, m, 0 if w["buy"] else 1)
            flags.append(w["buy"])
        assert sum(flags) == 4 and a.b == 0
        if name == "alternate":
            assert flags == [True, False] * 4
        with pytest.raises(ValueError):
            a.decide(m)
