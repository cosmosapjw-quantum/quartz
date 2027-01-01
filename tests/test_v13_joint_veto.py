import pytest
from tools.v13 import joint_veto as v


def test_fixed_order():
    assert v.order([2, 3, 4, 5, 6], 4, [[5, 0.1], [6, 0.1], [3, 0.8]]) == [
        4,
        3,
        5,
        6,
        2,
    ]
    with pytest.raises(ValueError):
        v.order([0, 1], 1, [[0, 0.4], [0, 0.6]])
    with pytest.raises(ValueError):
        v.order([0, 1], 1, [[0, float("nan")]])


def test_bad_choice_or_exhaustion():
    assert v.pick([1, 2, 3], lambda a: a == 1) == 2
    assert v.pick([1, 2, 3], lambda a: True) == 1
    assert v.pick([1, 2, 3], lambda a: False) == 1


def test_reject_early_and_corrupt():
    from tools.v13 import joint_veto_audit as a
    from tools.v13.joint_arena_audit import bounds

    own, other = {0, 8}, {22, 23}
    table, n = bounds(other, own | {12})
    row = dict(
        proposed=12,
        visits=[[12, 0.6], [24, 0.4]],
        probes=[dict(a=12, lost=True, table=table, nodes=n, ns=1)],
        best=12,
        extra_ns=12,
        cert={"elapsed": 3},
        elapsed=16,
        batches=[2],
        rows=2,
    )
    with pytest.raises(ValueError):
        a.probe(own, other, row)
    rest, n = bounds(other, own | {24})
    row["best"] = 24
    row["probes"].append(dict(a=24, lost=False, table=rest, nodes=n, ns=2))
    assert a.probe(own, other, row)["changed"] == 1
    row["probes"][1]["nodes"] = 0
    with pytest.raises(ValueError):
        a.probe(own, other, row)
