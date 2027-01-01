"""A5LEGACY paired budget and tactical regression tests."""

import pytest
from tools.v13 import a5_legacy as a


def test_pair_contract():
    first = dict(game="gomoku7", initial=[1, 21], seed=12, opponent="A1", seat=1)
    second = dict(first, seat=-1)
    a.verify_pair([first, second])
    for bad in (
        dict(seat=1),
        dict(game="chess"),
        dict(seed=13),
        dict(initial=[1, 22]),
        dict(opponent="OO"),
    ):
        with pytest.raises(ValueError):
            a.verify_pair([first, {**second, **bad}])


@pytest.mark.parametrize("k", ["it", "ec", "rows", "nb"])
def test_work_rejects_invalid_counters(k):
    t = dict(it=1, ec=2, rows=2, nb=1, wall_ms=1.0)
    for x in (True, -1, 1.0):
        with pytest.raises(ValueError):
            a.cost([dict(TR={**t, k: x}, A1=t)], "TR", "A1")


def test_logical_and_physical_differ():
    t = dict(it=16, ec=10, rows=7, nb=1, wall_ms=1.0)
    u = dict(it=11, ec=12, rows=12, nb=3, wall_ms=2.0)
    zero = dict(it=0, ec=0, rows=0, nb=0, wall_ms=0.01)
    pairs = [dict(actor="TR", TR=t, A1=u), dict(actor="A1", TR=zero, A1=u)]
    assert a.cost(pairs, "TR", "A1", True)["ratio"] == 10 / 12
    assert a.cost(pairs, "TR", "A1")["ratio"] == 5 / 12
    assert a.cost([dict(TR=t, A1=zero)], "TR", "A1")["ratio"] is None
    assert a.cost([], "TR", "A1")["ratio"] is None
    with pytest.raises(ValueError):
        a.cost([dict(TR=t, A1=dict(u, server_restart=True))], "TR", "A1")


def test_gq4_wdl_ignores_mate_distance():
    board = [0] * 49
    for i, m in enumerate([2, 1, 16, 5, 48, 6, 15, 3, 4, 14, 17, 18, 22, 10, 29, 0]):
        board[m] = (-1) ** i
    assert a.winning(board, 8, 1) and a.winning(board, 36, 1)
    assert not a.winning(board, 7, 1)
    assert a.forced_three(board, 7, 1)
    assert not a.forced_three([0] * 49, 7, 1)


def test_winner_and_alternate_audit():
    moves = [1, 21, 4, 22, 5, 23, 24, 8, 3, 6, 2]
    rows = [
        dict(
            player=(-1) ** i,
            actor="TR" if i % 2 == 0 else "A1",
            TR=dict(best=m, it=64),
            A1=dict(best=m),
            legal=49 - i,
        )
        for i, m in enumerate(moves)
        if i >= 2
    ]
    g = dict(game=a.G7, initial=moves[:2], moves=moves, seat=1, rows=rows, wdl=1)
    assert len(a.audit_g7(g)) == 9
    with pytest.raises(ValueError, match="winner"):
        a.audit_g7(dict(g, wdl=-1))
    rows[0]["A1"]["best"] = 1
    with pytest.raises(ValueError, match="alternate"):
        a.audit_g7(g)


def test_skipped_games_are_not_draws():
    def one(outcome):
        return dict(opponent="OO", wdl=outcome, rows=[])

    v = a.panel([[one(1), one(None)]])
    assert v["score"] == [0.5, 1.0] and v["wdlc"] == [1, 0, 0, 1]


def test_no_wrap():
    b = [0] * 49
    b[5:8] = [1] * 3
    assert not a.winning(b, 8, 1)
    b[7:10] = [1] * 3
    assert a.winning(b, 10, 1)


def test_reject_invalid_result():
    with pytest.raises(ValueError, match="wdl"):
        a.panel([[dict(opponent="OO", wdl=2, rows=[])]])


def test_archived_legacy():
    import json
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1]
        / "docs/research/quartz-alpha5-20270101/LEGACY.json"
    )
    r = json.loads(path.read_text())
    assert r["formal_P2"] is False
    assert r["asset"] == a.X1 and r["models"] == a.PINS
    assert r["legacy"]["wdlc"] == [11, 0, 21, 0]
    assert r["score_p05_p95"][0] < 0.45
    for k in ("A1", "TR"):
        for metric in ("moves", "it", "rows", "ec", "nb"):
            assert (
                sum(r["same_roots"][g][k][metric] for g in ("bypass", "search"))
                == r["same_roots"]["all"][k][metric]
            )
    assert r["reference"]["gomoku7"]["played"]["ratio"] is None
    assert len(r["reference"]) == 9
