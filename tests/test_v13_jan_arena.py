from tools.v13 import jan_arena_audit as chk
import pytest
from tools.v13 import jan_arena as a


def test_balanced_schedule():
    jobs = a.schedule()
    assert len(jobs) == len(set(jobs)) == 54
    assert all(a.t.SEEDS.index(s) != j for s, k, j in jobs)
    assert all(
        sum(s == r and k == lane for r, lane, j in jobs) == 2
        for s in a.t.SEEDS
        for k in a.GAMES
    )


def test_partial_pair_not_committed(tmp_path):
    assert a.loaded(tmp_path, "first", {}) is None
    (tmp_path / "first.json").write_text("{}")
    with pytest.raises(ValueError):
        a.loaded(tmp_path, "first", {})


def synthetic():
    return [
        dict(
            seed=s,
            lane=k,
            rank=j,
            q_seat=r,
            result="W" if i == j else "L",
            treatment="mask",
            overlap=0,
        )
        for i, s in enumerate(a.t.SEEDS)
        for k in a.GAMES
        for j in range(3)
        for r in [1, -1]
    ]


def test_synthetic_bias():
    z = chk.analyze(synthetic())
    assert z["diagonal"]["macro"] == [1, 1]
    assert z["new"]["macro"] == [0, 0]
    assert z["all"]["macro"][0] == pytest.approx(1 / 3)
    assert len(z["permutations"]) == 6
    assert z["matrix"][0][0] == [1, 1]


@pytest.mark.parametrize(
    "kind", ["drop", "duplicate", "control", "badscore", "missingrank"]
)
def test_bad_cells(kind):
    games = synthetic()
    if kind == "drop":
        games.pop()
    if kind == "duplicate":
        games[1] = games[0]
    if kind == "control":
        games[0]["treatment"] = "proof"
    if kind == "badscore":
        games[1]["result"] = "?"
    if kind == "missingrank":
        games[1]["rank"] = 8
    with pytest.raises(ValueError):
        chk.analyze(games)


def test_bounds():
    games = synthetic()
    for g in games:
        g["result"] = "C"
    assert chk.analyze(games)["all"]["macro"] == [0, 1]


def test_archived_cross_permutations():
    import json
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "docs/research/quartz-20270101/ARENA.json"
    x = json.loads(p.read_text())
    assert x["runner"] == a.digest(Path(a.__file__))
    assert x["audit"] == a.digest(Path(chk.__file__))
    assert x["prior"] == a.PIN == a.digest(a.PREV)
    assert x["binary"] == a.BINARY and x["eligible_for_release"] is False
    assert set(x["raw"]) == {f"{s}-{k}-{j}" for s, k, j in a.schedule()}
    assert x["summary"] == chk.analyze(x["games"])
    assert x["summary"]["pairs"] == dict(C=2, D=47, L=16, W=16)
    assert [g["pair_score"] for g in x["summary"]["censored"]] == [
        [0.5, 1.0],
        [0.0, 0.5],
    ]
    assert sum(g["turns"] for g in x["games"]) == 8846
    assert x["overlap"] == 0
    ops = json.loads(a.PREV.read_text())["training"]["ops"]
    assert all(
        g["opening"] == ops[g["lane"]][g["rank"]]["opening_hash"] for g in x["games"]
    )
    assert all(
        sum(g["counts"][arm]["sims"] for g in x["games"]) == x["work"][mode]["sims"]
        for arm, mode in a.MODES.items()
    )
