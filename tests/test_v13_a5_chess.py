import pytest
from tools.v13 import a5_chess as c
from tools.v13 import a5_review as r


def test_chess_labels():
    x = dict(actor="clone", side=-1, sims=1)
    assert c.label(x, -1) == 1
    assert c.label(x, 1) == -1
    assert c.label(x, 0) == 0
    assert c.label(x, None) is None
    assert c.label(dict(x, actor="sf"), 1) is None
    assert c.label(dict(x, sims=0), -1) is None
    with pytest.raises(ValueError):
        c.label(dict(x, actor="new"), 1)


def test_chess_roster():
    op = c.tr.read(r.OPS)["chess"]
    games = [
        dict(index=i, seat=s, section="eval", winner=s, opening=op[i]["opening_hash"])
        for i, s in c.schedule("eval")
    ]
    out = c.rating(games, "protocol", "anchor", "child")
    assert out["score"] == 1 and out["elo"] is None and not out["crossed"]
    for change in [
        dict(opening="elsewhere"),
        dict(winner=True),
        dict(seat=0),
        dict(section="self"),
    ]:
        with pytest.raises(ValueError):
            c.rating([games[0] | change, *games[1:]], "protocol", "anchor", "child")
    with pytest.raises(ValueError):
        c.rating(games, "protocol", "anchor", "child", 1)
    games[0]["winner"] = None
    assert c.rating(games, "protocol", "anchor", "child")["void"]


def test_review_pairs():
    rr = [
        dict(
            lane=k,
            seat=s,
            rank=i,
            late=False,
            result="W" if s == 1 else "L",
            candidate=dict(n=2, logical_blocks=1),
            opponent=dict(n=2, logical_blocks=2),
        )
        for k in r.d.GAMES
        for i, _, s in r.schedule(k)
    ]
    a = r.intervals(rr)
    assert a["score_p05"] == a["ratio_p95"] == 0.5
    rr[1]["candidate"] = {}
    assert r.intervals(rr)["score"] == 0.5
    with pytest.raises(ValueError):
        r.intervals(rr[:-1] + [rr[0]])
