"""The independent verifier uses only the published grid histories."""

from collections import Counter
import json
from pathlib import Path
import pytest

from tools.v13 import a3_confirm as c

PANEL = (
    Path(__file__).resolve().parents[1]
    / "docs/research/quartz-alpha3-20270101/rows.json"
)


def test_derived_values_and_counts():
    assert c.digest(PANEL) == c.PANEL
    result = c.check_panel(json.loads(PANEL.read_text()))
    counts = Counter((r["role"], r["delta"]) for r in result["strict"])
    assert counts == {("train", 1): 13, ("train", 2): 9, ("eval", 1): 3, ("eval", 2): 6}
    assert sum(len(r["values"]) for r in result["strict"]) == 154


def test_never_invent_an_argmax():
    assert c.unique({0: 1, 1: 1}) is None
    row = json.loads(PANEL.read_text())[0]
    with pytest.raises(ValueError, match="target mismatch"):
        c.policy(dict(row, corrected=31), dict((i, v) for i, v, _ in row["bounds"]))


def test_mandatory_pass_and_terminal():
    board = bytes([1, 2, 0] + [1] * 33)
    assert c.options("othello6", board, 2) == {36: board}
    assert c.table("othello6", board, 2) == {36: -1}
    assert c.options("othello6", bytes([1] * 35 + [0]), 2) == {}
    with pytest.raises(ValueError):
        c.recover("othello8", [64])


@pytest.mark.parametrize(
    ("lane", "moves"),
    [
        ("gravity_connect4", [2, 4, 2, 4, 2, 4, 2]),
        ("gomoku7", [2, 3, 10, 11, 18, 19, 26]),
        ("hex5", [4, 0, 8, 1, 12, 2, 16, 3, 20]),
    ],
)
def test_terminal(lane, moves):
    assert c.recover(lane, moves)[0] is None
    with pytest.raises(ValueError):
        c.recover(lane, moves + [0])


def test_conditional_and_transport_optimal_sets():
    from fractions import Fraction as F

    def maxima(q):
        return {i for i, w in q.items() if w == max(q.values())}

    tally = Counter()
    for r in json.loads(PANEL.read_text()):
        b = r["bounds"]
        p = {a: F(w) for a, w in r["visits"]}
        total = sum(p.values())
        p = {a: p.get(a, F()) / total for a, _, _ in b}
        floor = max(lo for _, lo, _ in b)
        keep = [a for a, _, hi in b if hi >= floor]
        top = [a for a, lo, _ in b if lo == floor]
        z = sum(p[i] for i in keep)
        pr = {i: p[i] / z if z else F(1, len(keep)) for i in keep}
        tr = {i: p[i] + ((1 - z) / len(top) if i in top else F()) for i in keep}
        same = maxima(pr) == maxima(tr)
        if "exact_nodes" in r:
            assert same
        assert (pr != tr) == r["distinct"]
        tally[r["role"], "different"] += int(not same)
        tally[r["role"], "strict_different_policy"] += int(r["strict"] and pr != tr)
    assert tally["train", "different"] == 2
    assert tally["eval", "different"] == 0
    assert tally["train", "strict_different_policy"] == 10
    assert tally["eval", "strict_different_policy"] == 1
