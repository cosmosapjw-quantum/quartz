import pytest

from tools.v13 import proto_heads as p


def test_aligned_schedule():
    rows = {p.search_seed(k, 0) for k in p.GAMES}
    assert len(rows) == 9 and min(rows) == 6400000
    with pytest.raises(ValueError):
        p.search_seed("hex5", 1)


def test_misbound_repeat():
    repeat = p.read(p.REPEAT)
    p.check_repeat(repeat, repeat["inputs"][1])
    with pytest.raises(ValueError):
        p.check_repeat(repeat, repeat["inputs"][0])
    repeat["checks"][0]["equal"] = False
    with pytest.raises(ValueError):
        p.check_repeat(repeat, repeat["inputs"][1])


def test_reject_deselected_family():
    from tools.v13 import proto_heads_audit as check

    ret = {"joint": [0.1, 0.15]}
    positive = {k: ret for k in set(p.GAMES.values())}
    seeds = {str(i): ret for i in (4109201, 4109202, 4109203)}
    assert check.transfer(positive, seeds, [], 0)
    positive["connect4"] = {"joint": [0, 0.2]}
    assert not check.transfer(positive, seeds, [], 0)
    del positive["connect4"]
    with pytest.raises(ValueError):
        check.transfer(positive, seeds, [], 0)


def test_raw_pair_bounds_and_invalid_seat():
    from tools.v13 import proto_heads_audit as check

    games = [
        dict(
            rank=0,
            lane=k,
            seed=p.search_seed(k, 0),
            training_seed=s,
            q_seat=seat,
            treatment=m,
            opening=k,
            result="C" if m == "CC" else "D",
        )
        for s in check.SEEDS
        for k in p.GAMES
        for seat in (-1, 1)
        for m in check.TREATMENTS
    ]
    values = check.recount(games)
    assert values["all"]["joint"] == [-0.5, 0.5]
    assert all(x["joint"] == [-0.5, 0.5] for x in values["omissions"].values())
    games[0]["opening"] = "other"
    with pytest.raises(ValueError):
        check.recount(games)
    games[0] = games[1].copy()
    with pytest.raises(ValueError):
        check.recount(games)


def test_pinned_development_cohort():
    from pathlib import Path
    from tools.v13 import proto_heads_audit as check

    new = p.OLD.with_name("quartz-proto-20270101")
    current = p.read(new / "HEADS.json")
    prior = p.read(p.OLD / "HEADS_PLAY.json")
    design = current["design"]
    assert current["source"] == p.digest(Path(p.__file__)) == design["source"]
    assert current["replay"] == p.digest(Path(check.__file__))
    assert design["protocol"] == p.PROTOCOL == p.digest(new / "HEADS_PROTOCOL.txt")
    assert design["previous_arena"] == p.PLAY == p.digest(p.OLD / "HEADS_PLAY.json")
    assert current["prior"] == p.PIN == p.digest(p.REPEAT)
    p.check_repeat(p.read(p.REPEAT), design["repeat"])
    assert design["training"] == prior["design"]["training"]
    assert len(design["checkpoints"]) == 12
    assert set(design["ops"]) == set(p.GAMES)
    for k, opening in design["ops"].items():
        assert len(opening) == 1
        assert (
            opening[0]["opening_hash"] != prior["design"]["ops"][k][0]["opening_hash"]
        )
    assert (
        current["games"] == 216
        and current["raw_pairs"] == 108
        and current["null_pairs"] == 27
    )
    table = current["paired"]
    assert current["advance_for_development"] == check.transfer(
        table["omissions"],
        table["seeds"],
        current["null_cost_mismatches"],
        current["overlap"],
    )
    assert current["eligible_for_release"] is False
    for m in check.TREATMENTS:
        assert current["summary"][m]["all"]["total"]["n"] == 54
        check.compare(table["scores"][m], current["summary"][m]["all"]["macro"])
    check.compare(current["effects"]["all"]["joint"], table["all"]["joint"])
