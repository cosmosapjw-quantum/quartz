"""Cross-check authority and orientation without relying on reported Elo."""

import json
from tools.v13 import a6_plan as plan
import pytest


def test_sealed_generation_and_legacy_protections():
    graph = plan.load()
    assert [r["id"] for r in graph["nodes"][-12:]] == [s[0] for s in plan.STEPS]
    assert (
        not graph["chess"]["threshold_crossed"]
        and graph["chess"]["human_rating"] is None
    )
    graph["chess"]["unattended"] = True
    with pytest.raises(ValueError):
        plan.validate(graph)


def test_pgn_scores():
    chess = pytest.importorskip("chess.pgn")
    field = plan.data("FIELD")
    groups = {}
    with (plan.DOC / "field.pgn").open() as f:
        while game := chess.read_game(f):
            assert not game.errors
            side = 1 if game.headers["White"] == "child" else -1
            clock = game.headers["Event"].split()[-1]
            key = (tuple(m.uci() for m in list(game.mainline_moves())[:8]), side)
            assert key not in groups.setdefault(clock, {})
            z = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}[game.headers["Result"]]
            groups[clock][key] = (1 + side * z) / 2
    assert groups["virtual"].keys() == groups["wall"].keys()
    for key, rows in groups.items():
        assert len(rows) == 32 and field[key]["score"] == sum(rows.values()) / 32
        assert all((op, -s) in rows for op, s in rows)


def test_new_lineage():
    data = json.loads((plan.DOC / "CYCLE.json").read_text())
    assert sum(len(x["summary"]["fit"]["losses"]) for x in data["results"]) == 70
    assert (
        data["results"][1]["summary"]["fit"]["parent"]
        == data["results"][0]["summary"]["fit"]["candidate"]
    )
