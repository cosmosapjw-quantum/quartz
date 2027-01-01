from copy import deepcopy
import pytest
from tools.v13 import a5_transition as t, a5_elo as e, a5_fixed as f


def make(n=2, game="chess"):
    base = dict(game=game, anchor="a" * 64, protocol="f" * 64)
    cand = "b" * 64
    ops = [f"{i:064x}" for i in range(n)]
    rows = [
        dict(
            game=game,
            protocol=base["protocol"],
            opening=o,
            first=a,
            second=b,
            score_first=int(a == cand),
        )
        for o in ops
        for a, b in [(cand, base["anchor"]), (base["anchor"], cand)]
    ]
    a = [dict(candidate=cand, checkpoint=1, openings=ops, rows=rows)]
    report = e.campaign(a, **base)["attempts"][0]
    w = [dict(registration=report["registration"], receipt=report["receipt"])]
    return dict(**base, attempts=a, witness=w, exclusions=[])


@pytest.mark.parametrize("game", ["chess", "othello6", "unseen"])
def test_first_threshold(game):
    assert t.allowed_training_sources(**make(1592, game)) == ("selfplay", "opponent")
    assert t.allowed_training_sources(**make(1593, game)) == ("selfplay",)
    assert t.decision(**make(80, game))["crossing"] is None


def test_receipts():
    for change in ("result", "admission", "exposed", "missing", "short", "protocol"):
        data = make()
        if change == "result":
            data["attempts"][0]["rows"][0]["score_first"] = 0.5
        elif change == "admission":
            data["witness"][0]["registration"] = "c" * 64
        elif change == "exposed":
            data["exclusions"] = ["0" * 64]
        elif change == "missing":
            data["witness"] = []
        elif change == "protocol":
            data["protocol"] = "d" * 64
        else:
            data["attempts"][0]["rows"] = data["attempts"][0]["rows"][:2]
        with pytest.raises(ValueError):
            t.allowed_training_sources(**data)


def test_persisted_pair(tmp_path):
    p = tmp_path / "g.gz"
    g = dict(opening="abc", seat=-1, winner=0)
    f.store(p, dict(game=g, hash=f.fingerprint(g), protocol="work"))
    assert f.load(p, "work", "abc", -1) == g
    with pytest.raises(ValueError):
        f.load(p, "clock", "abc", -1)
    bad = deepcopy(g)
    bad["winner"] = 1
    f.store(p, dict(game=bad, hash=f.fingerprint(g), protocol="work"))
    with pytest.raises(ValueError):
        f.load(p, "work", "abc", -1)


def test_void_crossing():
    games = [
        dict(opening=str(i), seat=seat, winner=seat) for i in (1, 2) for seat in (-1, 1)
    ]
    games[0]["winner"] = None
    r = f.estimate(games, "p", {"new": "n", "base": "b"})
    assert r["void"] and not r["crossed"] and r["complete_only"]["pairs"] == 1
    assert r["all_scores"] == [0.75, 1]
