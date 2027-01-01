import json
from pathlib import Path
from unittest.mock import patch
import pytest
from tools.v13 import a6_cycle as cycle, a6_proof as p
from quartz import panel_elo as pe, evaluate_panel


def test_schedule_and_shutdown():
    ops = list(range(8))
    assert len(list(cycle.jobs(ops, "train", True, False))) == 32
    assert all(j[3][1] == "clone" for j in cycle.jobs(ops, "train", False, True))
    assert len(list(cycle.jobs(ops, "eval", False, True))) == 64
    with patch("chess.engine.SimpleEngine.popen_uci", side_effect=AssertionError):
        assert cycle.a.opponent(None, False) is None


def test_threshold_only_by_audited_identity():
    c = pe._digest("id")
    h = pe._digest("receipt")
    spec = dict(game="chess", target=1000)
    assert cycle.permit(True, c, []) is True
    assert cycle.permit(False, c, []) is False
    seal = (dict(spec=spec, exclusions=[], attempts=[]), [], pe._digest(spec), h)
    with patch.object(
        cycle.target_pool,
        "audit",
        return_value=dict(receipt=h, first_crossing=dict(candidate=c)),
    ):
        assert cycle.permit(True, c, [], seal) is False
        with pytest.raises(ValueError):
            cycle.permit(True, c, ["missing"], seal)
        with pytest.raises(ValueError):
            cycle.permit(True, pe._digest("other"), [], seal)
    with pytest.raises(ValueError):
        cycle.permit(True, c, [], seal)


def test_immutable(tmp_path):
    z = tmp_path / "head"
    cycle.put(z, dict(a=1))
    cycle.put(z, dict(a=1))
    with pytest.raises(ValueError):
        cycle.put(z, dict(a=2))


def test_live_ledger():
    r = json.loads((p.DOC / "ARENA.json").read_text())
    ledger = json.loads((p.DOC / "LEDGER.json").read_text())
    assert evaluate_panel(**ledger) == r["panel"]
    assert r["overlap"] == 0 and r["panel"]["panel"]["score"] == 0.5
    assert (
        r["weights"]["M"]
        == json.loads((p.DOC / "FIT.json").read_text())["arms"]["M"]["sha"]
    )


def test_wire_binding():
    assert (
        cycle.digest(Path(cycle.__file__).with_name("a6_wire.py"))
        == json.loads((p.DOC / "WIRE.json").read_text())["source"]
    )
