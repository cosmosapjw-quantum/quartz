import itertools
import numpy as np
import pytest
from tools.v13 import joint_observe as o


def test_selective_unbiased_and_variance():
    for a, b in itertools.product((-1, -0.5, 0, 0.5, 1), repeat=2):
        full = np.array([a, b])
        targets = [o.selected(np.array([flag]), full)[0] for flag in (0, 1)]
        assert np.mean(targets) == a - b
        assert np.var(targets) == (a + b) ** 2


def test_unobserved_not_touched():
    assert o.selected(
        np.array([0, 1]), np.array([np.nan, 0.5, -1, np.nan])
    ).tolist() == [-1, -2]
    with pytest.raises(ValueError):
        o.selected(np.array([1]), np.array([np.nan, 0]))
    with pytest.raises(ValueError):
        o.selected(np.array([2]), np.array([0, 0]))


def test_pair_resets():
    rows = [dict(i=i, cert=i % 3 == 0) for i in range(7)]
    pairs, odd = o.complete(rows, True, False)
    assert [r["i"] for r in pairs] == [1, 2, 4, 5] and odd == []
    pairs, odd = o.complete(rows, False, True)
    assert [r["i"] for r in pairs] == [6, 5, 4, 3, 2, 1] and odd == [0]


def test_observer_learns_no_signal_and_rank_deficiency():
    x = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    z = o.fit(x, np.zeros(3))
    assert z["beta"] == [0.0, 0.0] and z["rank"] == 1
    z = o.fit(x, np.array([1.0, 2.0, 3.0]))
    assert np.allclose(z["beta"], [0.2, 0.4])
    with pytest.raises(ValueError):
        o.fit(x, np.array([np.nan, 2.0, 3.0]))


def test_sign_and_zero_probability():
    s = o.support([1, 0, -0.5, 0])
    assert s["zero_probability"] == "1/4" and s["pairs"] == 2
    assert o.support([1, 1])["zero_probability"] == "0"
    assert o.support([])["zero_probability"] == "1"
    with pytest.raises(ValueError):
        o.support([1])
    with pytest.raises(ValueError):
        o.support([0, 2])


def test_exact_orientation():
    from tools.v13 import joint_observe_audit as a

    z = a.exact([(1, 1, 0), (0.5, 0, 1)])
    assert (z["positive"], z["zero"], z["negative"], z["assignments"]) == (2, 1, 1, 4)
    z = a.exact([(1, 1, -1)])
    assert z["positive"] == z["assignments"] == 1
    with pytest.raises(ValueError):
        a.exact([(0, 1, 1)])
