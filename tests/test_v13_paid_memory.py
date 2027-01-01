from copy import deepcopy
import pytest

from tools.v13 import paid_memory as p


def test_timing():
    x = dict(rtt_ns=400, reply=dict(wall_ms=0.0002, request_wall_ms=0.0003))
    y = dict(rtt_ns=700, reply=dict(wall_ms=0.0003, request_wall_ms=0.0004))
    r = p.timings([dict(pair=[x, y]), dict(pair=[x, y])])
    assert r["rtt_after_minus_before_ns"]["total"] == 600
    assert r["server_less_search_ns"][0]["total"] == 200
    assert r["server_less_search_ns"][1]["total"] == 200
    z = deepcopy(y)
    z["reply"]["wall_ms"] = 0.1
    with pytest.raises(ValueError):
        p.timings([dict(pair=[z, y])])


def test_pair_order_and_input():
    req = dict(game="sample")
    rows = [
        dict(req=req, i=0, rep=i, order=[i % 2, 1 - i % 2], clock="wall", pair=[{}, {}])
        for i in range(4)
    ]
    p.coverage(rows, [req], "wall")
    for key, value in [
        ("order", [0, 1]),
        ("i", 5),
        ("rep", 9),
        ("req", {}),
        ("clock", "virtual"),
    ]:
        bad = deepcopy(rows)
        bad[1][key] = value
        with pytest.raises(ValueError):
            p.coverage(bad, [req], "wall")
    with pytest.raises(ValueError):
        p.coverage(rows[1:], [req], "wall")


def test_profile():
    assert (
        p.profile(
            'debug\n{"quartz164_tt_profile":{"peak_bytes":42,"cap_bytes":100,"hits":10,"puts":11}}'
        )["peak_bytes"]
        == 42
    )
    with pytest.raises(ValueError):
        p.profile(
            '{"quartz164_tt_profile":{"peak_bytes":102,"cap_bytes":100,"hits":10,"puts":11}}'
        )
    with pytest.raises(ValueError):
        p.profile("missing")


def test_order_controls_are_stable():
    from tools.v13.paid_memory_order import ordered

    rows = [dict(req=dict(game=k), i=i) for i, k in enumerate(["x", "y", "x", "y"])]
    assert [r["i"] for r in ordered(rows, True)] == [0, 2, 1, 3]
    assert [r["i"] for r in ordered(rows, False)] == [0, 1, 2, 3]
