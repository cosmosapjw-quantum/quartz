from tools.v13 import online_middle_audit as a
import pytest


def test_pair():
    x = a.pair([2, 1, 0, 1], [1, 0, 2, 0], True)
    assert x["u"] == 2 and x["early96"] == 3 and x["early112"] == 0 and x["mean"] == 1.5
    y = a.pair([2, 1, 0, 1], [1, 0, 2, 0], False)
    assert y["u"] == 2 and y["mean"] == 1.5
    with pytest.raises(ValueError):
        a.pair([2, 3, 0, 1], [1, 0, 2, 0], False)


def test_final_singleton():
    x = a.split([1, 2, 3])
    assert x == ([(1, 2)], 3)
    with pytest.raises(ValueError):
        a.split([1, 2])


def test_relaxed():
    a1, b = [0, 2, 1, 0], [0, 1, 0, 2]
    v = a.relaxed([a1, b, a1, b])
    assert v["unconstrained"] == 2 and v["balanced"] == 4
    x = [a1, b, [2, 0, 2, 0], [0, 0, 1, 2]]
    v = a.relaxed(x)
    assert v["unconstrained"] == v["balanced"] == 1
    assert (
        v["balanced"] < a.pair(a1, b, True)["oracle"] + a.pair(*x[2:], False)["oracle"]
    )
    with pytest.raises(ValueError):
        a.relaxed([b])
