import pytest
from tools.v13 import joint_score as a


def test_charged_delay():
    r = dict(start=7_000_000, split=7_500_000, finish=12_000_000)
    assert a.clock(r, 1, 7_000_000) == (1, 3_000_000, 5_000_000, 4500)
    assert a.clock(dict(r, finish=12_000_001), 1, 7_000_000)[0] == 0
    with pytest.raises(ValueError):
        a.clock(r, 1, 7_000_001)
    with pytest.raises(ValueError):
        a.clock(dict(r, split=0), 1, 0)
    assert a.clock(r, 0, 0)[-1] == 4000


def test_opportunity():
    assert a.classify([[2, -1, -1], [1, -1, -1]]) == (2, True)
    assert a.classify([[2, -1, 1], [1, -1, 1]]) == (None, False)
    assert a.classify([[2, -1, 1], [1, -1, -1]]) == (2, False)
    assert a.classify([[2, 1, 1], [1, 1, 1]]) == (2, False)
    with pytest.raises(ValueError):
        a.classify([[1, 0, 1], [1, 1, 1]])


def test_pair_ledger():
    assert a.delta([1, 0.5, 0], [0, 1, 0]) == dict(gain=1, loss=1, tie=1, net=0.5)
    with pytest.raises(ValueError):
        a.delta([1], [0.5, 1])


def test_debt_and_decision_are_distinct():
    from tools.v13.joint_delta import split

    x = dict(i=1, phase=0, j=0, seed=100, action=0, finish=9_000_000)
    b = dict(
        x,
        action=1,
        finish=8_000_000,
        call=None,
        proof={"bounds": [[0, -1, -1], [1, -1, -1]]},
    )
    group, d = split(x, b, {0: 1.0, 1: 0.0})
    assert group == "loss" and d["action"] == -1 and d["timing"] == 1 and d["net"] == 0
    with pytest.raises(ValueError):
        split(x, dict(b, phase=1), {})
