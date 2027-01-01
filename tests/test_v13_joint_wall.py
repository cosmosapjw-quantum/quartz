from tools.v13 import joint_wall as w
import pytest


def test_budget_boundaries():
    assert w.allowance("joint", 0) == 8000
    assert w.allowance("joint", 1) == 7999
    assert w.allowance("slack", 4_000_000) == 4000
    assert w.allowance("keep", 20_000_000) == 4000
    assert w.allowance("native", 20_000_000) == 8000
    assert w.allowance("proof4", 1) == 4000
    with pytest.raises(ValueError):
        w.allowance("joint", -1)
    with pytest.raises(ValueError):
        w.allowance("unknown", 10)


def test_interventions():
    losing = [[0, -1, -1], [1, -1, -1]]
    assert w.select("joint", losing) == 0
    assert w.select("keep", losing) is None
    assert w.select("proof8", [[0, -1, -1], [1, -1, 1]]) == 1
    assert w.select("joint", [[0, -1, 1], [1, -1, 1]]) is None


def test_rotation():
    for j in range(len(w.ARMS)):
        assert set(w.order(j, 0)) == set(w.ARMS)
        assert w.order(j, 0) == w.order(j, 1)[::-1]
    assert len({w.order(j, 0)[0] for j in range(7)}) == 7
