import pytest
from tools.v13 import proto_arena as m


def test_schedule():
    calls = m.schedule()
    assert len(calls) == len(set(calls)) == 192
    assert calls[:2] == [(0, "GQ4", "A1", True), (0, "GQ4", "A1", False)]
    assert calls[4:6] == [(1, "GQ", "A1", False), (1, "GQ", "A1", True)]


def test_orbit():
    x = [0, 1, 7, 9]
    assert m.canonical(x) == m.canonical([6, 5, 13, 11]) == m.canonical([7, 9, 0, 1])
    assert m.canonical(x) != m.canonical([0, 1, 7, 23])
    for z in ([1, 2, 3, 3], [1, 2, 3, 49], [1, 2], [-1, 0, 1, 2]):
        with pytest.raises(ValueError):
            m.canonical(z)


def test_request_order():
    from tools.v13.proto_arena_time import requests

    games = [
        {
            "key": [0, "GQ4", "A1", True],
            "moves": [
                {
                    "arm": "GQ4",
                    "best": 7,
                    "cert": {"bounds": [[5, -1, 1]]},
                    "probes": [{"a": 5, "table": []}, {"a": 7, "table": []}],
                },
                {"arm": "A1", "best": 3, "cert": None},
                {"arm": "GQ4", "best": 4, "cert": {"bounds": [[4, 1, 1]]}},
            ],
        }
    ]
    seq = list(requests([{"moves": [0, 1, 2, 8]}], games))
    assert [(k, x) for k, x, z in seq] == [
        ("GQ4-root", [0, 1, 2, 8]),
        ("GQ4-post", [0, 1, 2, 8, 5]),
        ("GQ4-post", [0, 1, 2, 8, 7]),
        ("GQ4-root", [0, 1, 2, 8, 7, 3]),
    ]


def test_work_and_seat():
    from tools.v13 import proto_arena_audit as audit

    audit.verified_work({"nodes": 5, "ns": 1}, [0] * 4, 17)
    with pytest.raises(ValueError):
        audit.verified_work({"nodes": 17, "ns": 1}, [0] * 4, 17)
    with pytest.raises(ValueError):
        audit.verified_work({"nodes": 5, "ns": 0}, [0] * 4, 17)
    with pytest.raises(ValueError, match="side"):
        audit.replay(
            {"opening_id": "o", "moves": [0, 1, 2, 3]},
            {
                "opening": "o",
                "key": [1, "GQ4", "A1", True],
                "moves": [{"arm": "GQ4", "best": 4, "seed": 5801104, "side": "Y"}],
            },
        )


def test_rejects_altered_post_proof():
    from tools.v13 import proto_arena_audit as audit

    own, opp = {0, 1}, {10, 11}
    table, _ = audit.bounds(opp, own | {12})
    assert max(lo for _, lo, _ in table) < 1
    item = dict(
        visits=[[12, 1.0]],
        proposed=12,
        best=12,
        rows=1,
        batches=[1],
        extra_ns=100,
        elapsed=220,
        cert={"elapsed": 75},
        probes=[
            dict(a=12, nodes=45, ns=77, lost=False, table=[v.copy() for v in table])
        ],
    )
    assert audit.probe(own, opp, item)["changed"] == 0
    item["probes"][0]["table"][0][1] = 2
    with pytest.raises(ValueError, match="proof"):
        audit.probe(own, opp, item)


def test_timings_are_pooled_only_with_corresponding_requests():
    from tools.v13.proto_arena_time import aggregate

    rows = [
        dict(
            type=k,
            actions=5,
            old=dict(nodes=100, ns=90, wall_ns=100),
            new=dict(nodes=6, ns=1, wall_ns=w),
        )
        for k, w in zip(("GQ-root", "GQ4-root", "GQ4-post"), (90, 20, 30), strict=True)
    ]
    result = aggregate(rows)
    assert result["GQ4"]["wall_speedup"] == 4
    assert result["GQ4"]["internal_speedup"] == 90
    assert result["all"]["bounds"] == 15
