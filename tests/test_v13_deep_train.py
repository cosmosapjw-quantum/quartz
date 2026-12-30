import pytest
from tools.v13.deep_train import MODES, SEEDS, check_fits, select_openings


def test_fresh_orbits_only():
    offered = [dict(opening_hash=q) for q in ("a", "b", "c", "b", "d", "e")]
    assert [o["opening_hash"] for o in select_openings(offered, {"a", "c"})] == [
        "b",
        "d",
        "e",
    ]
    with pytest.raises(ValueError):
        select_openings(offered, {"a", "b", "c"})


@pytest.mark.parametrize(
    "fault", ["steps", "order", "training", "seed", "treatment", "ckpt_sha256"]
)
def test_matched_fit_guard(fault):
    rows = [
        dict(
            seed=s,
            treatment=m,
            steps=255,
            training="panel",
            order=str(s),
            ckpt_sha256=f"{s}{m}",
            verified_reload=True,
        )
        for s in SEEDS
        for m in MODES
    ]
    check_fits(rows, "panel")
    rows[0][fault] = rows[1][fault] if fault in ("ckpt_sha256", "treatment") else "X"
    with pytest.raises(ValueError):
        check_fits(rows, "panel")


@pytest.mark.parametrize("fault", ["seat", "seed", "opening", "result"])
def test_crossover_requires_both_seats(fault):
    from tools.v13.deep_train_play import check_panel, GAMES

    ops = {lane: [dict(opening_hash=f"{lane}-{i}") for i in range(3)] for lane in GAMES}
    games = [
        dict(
            lane=lane,
            seed=SEEDS[0],
            result="D",
            q_seat=seat,
            opening=ops[lane][0]["opening_hash"],
            treatment=m,
        )
        for lane in GAMES
        for m in ("mask", "proof")
        for seat in (1, -1)
    ]
    check_panel(games, ops, SEEDS[0])
    if fault == "seat":
        games[0]["q_seat"] = -1
    else:
        games[0][fault] = "bad"
    with pytest.raises(ValueError):
        check_panel(games, ops, SEEDS[0])


def test_counterfactual_must_exclude_all_generators_and_nonunique_targets():
    from tools.v13.deep_train_tactics import eligible

    x = {"key": "position", "action": 3, "safe": [3]}
    origins = {"position": {3, 5}}
    assert eligible(x, origins, 4)
    assert not eligible(x, origins, 3)
    assert not eligible(x, origins, 5)
    assert not eligible(dict(x, safe=[3, 4]), origins, 4)
    assert not eligible(dict(x, safe=[4]), origins, 4)


def test_censored_scores_are_bounds_not_draws():
    from tools.v13.deep_train_audit import tally

    assert tally([dict(result=k) for k in "CWDL"])["score"] == [0.375, 0.625]
    with pytest.raises(ValueError):
        tally([dict(result="")])
