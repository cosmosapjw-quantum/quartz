"""Failure and fairness tests without the workstation assets or CUDA."""

import pytest

from tools.v13.dev_learning import SOURCES, matched, verify_pair
from tools.v13.learning_guard import evaluation_weights


def sample():
    opening = dict(indices=[], moves=[], open_plies=0, opening_hash="dev")
    pair = dict(gid=3, games=[])
    for arm in SOURCES:
        row = dict(
            game_id=3,
            arm=arm,
            lane="tictactoe",
            ply=0,
            opening_hash="dev",
            chosen_idx=0,
            visit_probs=[[0, 1.0]],
            legal=[0, 1],
            planes=[0] * 9,
            player=1,
            finished=True,
            z=1,
            terminal_z=1,
        )
        pair["games"].append(
            dict(
                seed=42,
                opening=opening,
                moves=[0],
                rows=[row],
                arm=arm,
                off_support=0,
                outcome=1,
            )
        )
    return pair, opening


def check(pair, opening):
    # Mock final rules replay here only. Real panel audit uses the frozen RC.
    return verify_pair(pair, "tictactoe", opening, 42, lambda *args: None)


def test_ply_matching():
    assert matched(list(range(7)), 3) == [0, 3, 6]
    assert matched(list(range(5)), 1) == [0]
    with pytest.raises(ValueError):
        matched([1], 2)


def test_pair_quarantine():
    pair, opening = sample()
    assert check(pair, opening) == "ok"
    game = pair["games"][0]
    game["rows"][0]["visit_probs"] = [[1, 1.0]]
    with pytest.raises(ValueError, match="support"):
        check(pair, opening)
    game["off_support"] = 1
    assert check(pair, opening) == "off_support"


def test_reject_mismatched_seed_or_value():
    pair, opening = sample()
    game = pair["games"][1]
    game["seed"] = 43
    with pytest.raises(ValueError):
        check(pair, opening)
    game["seed"] = 42
    game["rows"][0]["z"] = -1
    with pytest.raises(ValueError):
        check(pair, opening)


def test_censored_draw_is_not_a_label():
    pair, opening = sample()
    pair["games"][0]["outcome"] = None
    with pytest.raises(ValueError, match="censored"):
        check(pair, opening)


def test_common_eval_weights():
    pair, _ = sample()
    x, y = [g["rows"][0] for g in pair["games"]]
    for weights in evaluation_weights([x, y, y]):
        assert weights == [0.5, 0.25, 0.25]


def test_mask_only_unsupported_rows():
    from tools.v13.dev_learning import rows_for_loss

    pair, _ = sample()
    game = pair["games"][0]
    first = game["rows"][0]
    game["rows"].append(dict(first, chosen_idx=1))
    game["off_support"] = 1
    assert rows_for_loss(game, True) == [first]
    assert len(game["rows"]) == 2
    with pytest.raises(ValueError):
        rows_for_loss(game, False)
