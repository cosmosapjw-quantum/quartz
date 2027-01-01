from copy import deepcopy
import pytest
from tools.v13 import paid_leaf as p, paid_score as s


def unit():
    return dict(
        offer=dict(seed=1),
        buy=False,
        actual=dict(sims_total=160),
        keys=[["root"]],
        work=dict(requests=[1], graphs=[[1, 1]], real_rows=1, slots=1),
    )


def frames():
    off = unit()
    on = deepcopy(off)
    on.update(
        buy=True,
        keys=[["root"], ["new"]],
        work=dict(requests=[1, 1], graphs=[[1, 1], [1, 1]], real_rows=2, slots=2),
    )
    return off, on


def test_no_reuse():
    x, y = frames()
    p.pair(x, y)
    y["keys"][1] = ["root"]
    with pytest.raises(ValueError):
        p.pair(x, y)


@pytest.mark.parametrize("bad", ["offer", "slots", "sims", "prefix", "bill"])
def test_intervention(bad):
    x, y = frames()
    if bad == "offer":
        y["offer"] = None
    if bad == "slots":
        y["work"]["slots"] += 11
    if bad == "sims":
        y["actual"]["sims_total"] -= 1
    if bad == "prefix":
        y["keys"][0] = ["other"]
    if bad == "bill":
        y["work"]["real_rows"] = 1
    with pytest.raises(ValueError):
        p.pair(x, y)


def test_shadow_expectation():
    assert s.supplement([-2, -1] + [0] * 46, 24) == -1.5
    with pytest.raises(ValueError):
        s.supplement([0], 2)
