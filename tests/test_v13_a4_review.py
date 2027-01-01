import pytest
from tools.v13 import a4_review as r


def test_recreate_screen():
    x = r.c.read(r.c.a.DOC / "REVIEW.json")
    stats = r.screen(x["results"])
    for k in ["score", "score_p05", "timely_p05", "ratio", "ratio_p95"]:
        assert stats[k] == pytest.approx(x["screen"][k])
    assert stats["score_p05"] < 0.45 and stats["ratio_p95"] > 0.70
    for a in r.c.ARMS:
        group = [g for g in x["results"] if g["model"] == a]
        assert r.metric(group) == x["arms"][a]


def test_no_double_count():
    rows = r.c.read(r.c.a.DOC / "REVIEW.json")["results"]
    with pytest.raises(ValueError, match="panel"):
        r.screen(rows[:-1] + rows[:1])


def test_interrupted_closed_and_empty_cost():
    row = r.fold(
        dict(
            lane="hex5",
            seat=1,
            model="FAST",
            rank=0,
            result="C",
            failure=dict(actor="FAST", ns=10000000),
            turns=[],
        )
    )
    assert row["late"] and row["candidate"]["failed"] == 1
    assert r.prev.score([row]) == [0, 1]
    assert r.prev.score([row], True) == [0, 0]
    assert r.prev.ratio(0, 0) is None


def test_cost_binds_to_replay():
    r1 = r.c.read(r.c.a.DOC / "REVIEW.json")
    r2 = r.c.read(r.c.a.DOC / "REPLAY.json")
    assert {k: v["stream"] for k, v in r2["raw"].items()} == r1["raw"]
    for a in r.c.ARMS:
        for side in r.SIDE:
            x = r1["arms"][a]["totals"][side]
            y = r2["by_arm"][a][side]
            assert x["n"] == y["turns"]
            assert all(
                x.get(k, 0) == y.get(k, 0)
                for k in (*r.FIELDS, "late", "exact", "dropped", "expired")
            )
