from tools.v13 import joint_panel as p, future_mid as old
import pytest


def test_new_seeds():
    used = {old.seed(k, i) for k in old.LANES for i in range(old.N)}
    new = {p.seed(k, i) for k in p.LANES for i in range(p.N)}
    assert not used & new and len(new) == 480
    with pytest.raises(ValueError):
        p.seed(p.LANES[0], 96)


def test_disjoint():
    r = dict(orbit="ac", player=1)
    p.disjoint([r], [dict(r, orbit="other")])
    with pytest.raises(ValueError):
        p.disjoint([r], [r])
