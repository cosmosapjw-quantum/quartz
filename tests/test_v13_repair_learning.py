"""Regression coverage for the 2026-12-29 learning audit."""
from pathlib import Path

import pytest

from tools.v13.learning_guard import (
    Exclusion, FAMILIES, LearningHold, balanced_eval, evaluation_weights,
    flatten, learning_claim, opening_pools, panel_design, sample_pool,
)


def row(i, arm="B", game=0):
    return dict(lane="tictactoe", player=1, planes=[int(i == j) for j in range(9)],
                opening_hash=f"o{i}", game_id=game, arm=arm, legal=[2, 3],
                finished=True, z=1., terminal_z=1., visit_probs=[[2, 1.]])


def test_overlap_removed_as_whole_trajectory_and_exhaustion_is_a_hold():
    guard = Exclusion("tictactoe", [row(0)])
    games = [[row(1), row(0)], [row(1), row(8)], [dict(row(4), opening_hash="o0")]]
    with pytest.raises(LearningHold, match="exhausted"):
        guard.select(games)
    kept, report = guard.select(games + [[row(1), row(4)]])
    assert kept == [[row(1), row(4)]]
    assert report["dropped"] == {"exact": 1, "orbit": 1, "opening": 1}
    assert guard.batch(flatten(kept), len) == 2


@pytest.mark.parametrize("bad", [row(0), row(8), dict(row(1), opening_hash="o0"),
                                  dict(row(1), legal=[3]), dict(row(1), visit_probs=[]),
                                  dict(row(1), terminal_z=-1), dict(row(1), lane="othello8")])
def test_final_batch_refuses_reintroduced_bad_data(bad):
    guard = Exclusion("tictactoe", [row(0)])
    with pytest.raises(ValueError):
        guard.batch([row(4), bad], lambda _: pytest.fail("leaked into batch"))


def test_mixed_source_eval_balances_whole_games_and_value_weights():
    first = [[row(0)], [row(4), row(1)], [row(1, game=1)]]
    second = [[row(1, arm="G")]]
    data = balanced_eval("tictactoe", [first, second], [row(0)])
    assert data == first[1] + second[0]
    assert evaluation_weights(data) == [[.25, .25, .5]] * 2
    with pytest.raises(LearningHold):
        balanced_eval("tictactoe", [[[row(8)]], second], [row(0)])
    with pytest.raises(LearningHold):
        evaluation_weights([dict(row(4), finished=False)])


def test_panel_design_boundary():
    assert panel_design(9)["min_all_wins"] == 12
    design = panel_design(10)
    assert design["min_all_wins"] == 13
    assert design["planned_panels"] == 80 and design["critical_wins"] == 56
    assert design["sign_power_lower"] == pytest.approx(.8162604677401567)
    assert design["alpha"] == 1/4400
    with pytest.raises(ValueError):
        panel_design(0)


def fits(n):
    return [dict(denominator="matched_rows", panel=p, arm=a, mode="H0",
                 seed=2*p + i, metrics={key: {f: (1. if a == "B" else .5) for f in FAMILIES}
                                        for key in ("family_mse", "family_ce")})
            for p in range(n) for i in range(2) for a in ("B", "G")]


def test_claim_uses_all_16_tests_and_requires_positive_mean():
    def claim(records, n=80):
        return learning_claim(records, 10, n, ("B", "H0"), ("G", "H0"))
    assert claim(fits(4), 4)["status"] == "UNRESOLVED_UNDERPOWERED"
    records = fits(80)
    out = claim(records)
    assert out["status"] == "SUPPORTED" and len(out["endpoints"]) == 16
    records[1]["metrics"]["family_ce"]["go"] = 100.
    assert claim(records)["status"] == "NOT_SUPPORTED"
    for r in records:
        r["metrics"]["family_ce"]["go"] = 1.
    assert claim(records)["endpoints"]["ce/go"]["wins"] == 0
    with pytest.raises(LearningHold):
        claim(records + records[:1])
    with pytest.raises(LearningHold):
        claim(records[:-1])
    records[-1]["seed"] = 0
    with pytest.raises(LearningHold):
        claim(records)


def test_role_pool_is_reproducible_and_refuses_overdraw():
    pools = {"eval": {"a": list(range(16))}, "train": {"a": list(range(16,32))}}
    draw = sample_pool(pools, "eval", 16, 12)
    assert draw == sample_pool(pools, "eval", 16, 12)
    assert set(draw["a"]).isdisjoint(sample_pool(pools, "train", 16, 12)["a"])
    with pytest.raises(LearningHold):
        sample_pool(pools, "train", 17, 1)


def test_actual_rust_opening_orbits():
    import os
    if "QUARTZ_LEARNING_PROBE" not in os.environ:
        pytest.skip("set QUARTZ_LEARNING_PROBE for the real CPU-only encoder and UCI check")
    from tools.v13.l02_architectures import ALL_LANES, PlanesEncoder
    from tools.v13.client_v13 import PersistentServerV13
    from contextlib import closing
    binary = Path(os.environ["QUARTZ_LEARNING_PROBE"])
    with closing(PlanesEncoder(binary)) as enc, closing(PersistentServerV13(
            binary, env={"QUARTZ_V12_RULES_PROBE": "1"})) as probe:
        for stage in ("L02", "L03", "L04"):
            pools = opening_pools(enc, binary, ALL_LANES, stage)
            for lane in ALL_LANES:
                ops = pools["eval"][lane] + pools["train"][lane]
                assert len({op["opening_hash"] for op in ops}) == 32
                if lane == "chess":
                    for op in ops:
                        names = op["moves"]
                        actions = probe.send({"cmd": "move", "game": lane, "moves": names,
                                              "diagnostic_legal_only": True})["response"]["actions"]
                        assert sorted(dict(actions)) == sorted(enc.read(lane, op["indices"])["legal"])
