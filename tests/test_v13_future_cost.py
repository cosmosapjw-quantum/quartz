import pytest
from tools.v13 import future_cost as f


def test_openings():
    import os
    import sys
    from unittest.mock import patch

    with patch.dict(os.environ), patch.object(sys, "path", list(sys.path)):
        ops = f.openings()
    assert len(ops) == 24
    assert len({o["sha"] for o in ops}) == 24
    assert all(o["split"] == "dev" for o in ops)


def test_bound():
    u = f.tally([b"a", b"b", b"a"])
    assert u == dict(seen=3, unique=2, duplicate=1)
    assert f.tally([])["unique"] == 0
    with pytest.raises(ValueError):
        f.tally([1])


def test_gate():
    from tools.v13.future_cost_gate import choose

    assert choose([[0, -1, 1], [1, -1, 1]]) is None
    assert choose([[0, -1, 1], [1, 1, 1]]) == 1
    assert choose([[0, -1, -1], [1, -1, 1]]) == 1
    assert choose([[0, 0, 0], [1, 0, 0]]) == 0
    for bad in ([], [[42, 1, -1]], [[0, 1, 1], [0, 0, 1]], [[1, 1, 2]]):
        with pytest.raises(ValueError):
            choose(bad)


def test_bounds_depend_on_max_of_others():
    from tools.v13.future_cost_audit import check_bounds

    case = dict(legal=[0, 1], values=[-1, 0], player=1)
    row = dict(side=1, bounds=[[0, -1, -1], [1, -1, 1]], skip=1, gate=None)
    assert check_bounds(row, case) == {0: -1, 1: 0}
    for change in (
        dict(bounds=[[0, -1, 1], [1, -1, 1]]),
        dict(skip=0),
        dict(side=-1),
        dict(gate={}),
        dict(bounds=[[0, -1, -1], [1, 1, 1]]),
    ):
        with pytest.raises(ValueError):
            check_bounds(row | change, case)


def test_complete_discrete_intervals():
    from itertools import product
    from tools.v13.future_cost_gate import choose

    values = (-1, 0, 1)
    intervals = [(a, b) for a, b in product(values, repeat=2) if a <= b]
    for pairs in product(intervals, repeat=3):
        action = choose([[i, *ab] for i, ab in enumerate(pairs)])
        worlds = list(product(*(range(lo, hi + 1) for lo, hi in pairs)))
        allowed = [i for i in range(3) if all(w[i] == max(w) for w in worlds)]
        assert action == (allowed[0] if allowed else None)


def test_threats():
    from tools.v13.future_cost_audit import certify

    assert certify({0, 1, 2}, {8, 9, 11}, 3, "win")
    assert certify({0, 1, 6}, {7, 8, 9}, 10, "block")
    assert certify({1, 2}, {8, 13}, 3, "win3")
    assert not certify({1, 2}, {8, 9, 10}, 3, "win3")
    assert certify({7, 8, 17}, {1, 2, 3}, 4, "lost")


def test_transfer_geometry():
    from tools.v13.future_cost_replay import options, won

    assert won({0, 5, 10, 15, 20}, 20, 1, True)
    assert not won({0, 5, 10, 15, 20}, 20, -1, True)
    assert won({1, 2, 3, 4}, 4, -1, False)
    assert not won({5, 6, 7, 8}, 8, -1, False)
    opts, route = options("gravity_connect4", [0, 0, 1])
    assert opts[0] == 14 and route == [0, 7, 1]


def test_receipts():
    from pathlib import Path
    import json
    from tools.v13 import future_cost_audit as a
    from tools.v13.future_cost_gate import choose

    root = Path(__file__).resolve().parents[1] / "docs/research/quartz-mid-20270101"
    data = json.loads((root / "COST.json").read_text())
    mid = json.loads((root / "COST_MID.json").read_text())
    assert data["native"]["provenance"]["manifests"] == a.MANIFESTS
    assert data["audit"] == a.digest(Path(a.__file__))
    assert data["gpu"]["provenance"]["gate"] == mid["gate"]
    assert mid["panel"] == json.loads((root / "PANEL.json").read_text())["panel"]
    assert len(mid["lanes"]) == 5
    for lane, rows in mid["lanes"].items():
        assert len(rows) == 96 and len({z["orbit"] for z in rows}) == 96
        assert all(choose(r["bounds"]) == r["chosen_idx"] for r in rows)
    for x in data["gpu"]["results"].values():
        t = x["total"]
        assert t["base_rows"] == 8833 and t["gate_rows"] == 3466
        assert t["gate_loss"] <= t["base_loss"]
        assert t["skip"] == t["base_calls"] - t["gate_calls"] == 721
        assert t["sensitive_skips"] == 151 and t["forced_loss_skips"] == 552


def test_transfer_receipt():
    import json
    from pathlib import Path
    from tools.v13 import future_cost_replay as r

    root = Path(__file__).resolve().parents[1] / "docs/research/quartz-mid-20270101"
    mid = json.loads((root / "COST_REPLAY.json").read_text())
    assert mid["decisions"] == r.digest(root / "COST_MID.json") and mid[
        "source"
    ] == r.digest(Path(r.__file__))
    assert sum(v.get("skip", 0) for v in mid["lanes"].values()) == 203
    assert sum(v.get("replayed_actions", 0) for v in mid["lanes"].values()) == 4269
    for x in mid["lanes"].values():
        assert x.get("skip", 0) == sum(x.get(k, 0) for k in ("win", "unique", "loss"))
