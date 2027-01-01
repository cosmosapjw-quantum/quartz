from tools.v13 import joint_replica as r


def test_replicate_all():
    s = r.schedule()
    assert len(set(s)) == 136
    assert s[:4] == r.v.schedule()[:4]
    assert set(q[0] for q in s) == set(range(34))


def test_opening_cluster():
    from tools.v13.joint_replica_audit import paired
    import pytest

    groups = {
        x: [
            dict(key=k, score=int(x == "GQ4" and k[-1]))
            for k in r.schedule()
            if k[1] == x
        ]
        for x in ("GQ", "GQ4")
    }
    x = paired(groups)
    assert x["paired_bounds"] == [0.5, 0.5] and x["better"] == 34 and x["ties"] == 34
    groups["GQ"].pop()
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        paired(groups)
