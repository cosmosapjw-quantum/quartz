import pytest
from tools.v13 import online_slot as s


def test_disjoint_greedy():
    pool = [[13, 2, 2], [13, 3, 2], [17, 10, 3], [17, 23, 3], [17, 12, 3]]
    data = dict(pool=pool, seed=11, mode="coverage", hits=[0, 1], picks=[0, 2])
    s.audit_pick(data, 10)
    for bad in [
        dict(picks=[0, 1]),
        dict(picks=[0, 0]),
        dict(picks=[0, 7]),
        dict(hits=[-1, 0]),
        dict(hits=[0]),
    ]:
        with pytest.raises(ValueError):
            s.audit_pick(dict(data, **bad), 10)
    s.audit_pick(dict(data, mode="random", picks=[0, 1]), 10)


def test_slot_boundaries():
    data = dict(hits=[], picks=[], pool=[], mode="coverage")
    for rows in (1, 2, 12):
        s.audit_pick(data, rows)
    for n in (0, 13):
        with pytest.raises(ValueError):
            s.audit_pick(data, n)
    for n in (1, 12):
        with pytest.raises(ValueError):
            s.audit_pick(dict(data, pool=[[1, 5, 3]], hits=[0], picks=[0]), n)


def test_charge():
    row = dict(
        actual=dict(gpu_blocks=1, sims_total=48),
        work=dict(
            slots=12, real_rows=3, requests=[3], graphs=[[3, 12]], uniform_rows=0
        ),
        keys=[["x", "y", "z"]],
    )
    s.charge(row, "short")
    for change in [
        dict(slots=48),
        dict(real_rows=2),
        dict(uniform_rows=1),
        dict(graphs=[[1, 1], [2, 12]]),
    ]:
        with pytest.raises(ValueError):
            s.charge(dict(row, work=dict(row["work"], **change)), "short")


def test_replay_rejects_tamper():
    from copy import deepcopy
    from tools.v13.online_slot_audit import verify

    data = dict(legal=[4, 5], values=[0, 1])

    def make(mode):
        n = 2 if mode == "none" else 3
        return dict(
            i=0,
            tag="short",
            seed=8,
            mode=mode,
            trace=dict(
                picks=[] if n == 2 else [0],
                pool=[] if n == 2 else [[5, 0, 2]],
                hits=[] if n == 2 else [1],
                seed=8,
                mode=mode,
            ),
            actual=dict(gpu_blocks=1, chosen_idx=4 if n == 2 else 5, sims_total=48),
            work=dict(
                slots=12, real_rows=n, requests=[n], graphs=[[n, 12]], uniform_rows=0
            ),
            keys=[list("ABC"[:n])],
            rtt=8,
            timing=[[1, 2, 3]],
        )

    x = {mode: make(mode) for mode in s.MODES}
    ref = deepcopy(x["none"])
    assert verify(x, "short", 8, ref, data)["coverage"]["gain"] == 1
    for mode, field, bad in [
        ("none", "seed", 9),
        ("coverage", "keys", [list("ADC")]),
        ("random", "keys", [list("ABX")]),
    ]:
        y = deepcopy(x)
        y[mode][field] = bad
        with pytest.raises(ValueError):
            verify(y, "short", 8, ref, data)
