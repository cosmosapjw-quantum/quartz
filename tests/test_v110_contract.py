"""v1.1.0 request contract, budget scope and version reporting (audit findings F3 and F4).

Runs the server binary named by QUARTZ_BIN (default: target/release/mcts_demo) on CPU,
without an evaluator, so it needs no GPU and no model files.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("QUARTZ_BIN", str(ROOT / "target/release/mcts_demo")))

pytestmark = pytest.mark.skipif(
    not BIN.exists(), reason=f"server binary not built: {BIN}"
)


def ask(*reqs: dict, env: dict | None = None) -> list[dict]:
    e = dict(os.environ, RAYON_NUM_THREADS="1")
    e.pop("QUARTZ174_REQUIRE_EVALUATOR", None)
    e.update(env or {})
    text = "".join(json.dumps(r) + "\n" for r in reqs)
    p = subprocess.run(
        [str(BIN), "--server"],
        input=text,
        text=True,
        capture_output=True,
        timeout=180,
        env=e,
    )
    out = [json.loads(line) for line in p.stdout.splitlines() if line.strip()]
    assert len(out) == len(reqs), (p.returncode, p.stdout[-2000:], p.stderr[-2000:])
    return out


def mv(game: str, **kw) -> dict:
    return {
        "cmd": "move",
        "game": game,
        "controller_mode": "quartz_prod",
        "iters": 16,
        "seed": 7,
        **kw,
    }


EMPTY = {
    "tictactoe": 9,
    "gravity_connect4": 42,
    "hex5": 25,
    "gomoku7": 49,
    "gomoku15_omok": 225,
}
# One player-1 stone at a cell that is legal for every board above (row 0 for gravity).
ONE_STONE = {
    "tictactoe": 4,
    "gravity_connect4": 3,
    "hex5": 12,
    "gomoku7": 24,
    "gomoku15_omok": 112,
}


def code(r: dict) -> str | None:
    return r.get("error_code")


def test_version_flag_and_command():
    p = subprocess.run(
        [str(BIN), "--version"], capture_output=True, text=True, timeout=30, check=True
    )
    assert p.stdout.startswith("mcts_demo 1.3.0 ")
    (v,) = ask({"cmd": "version"})
    assert v == {
        "name": "quartz-mcts",
        "binary": "mcts_demo",
        "version": "1.3.0",
        "api_version": "1.1",
    }


def test_missing_game_is_rejected():
    (r,) = ask({"cmd": "move", "moves": [], "controller_mode": "quartz_prod"})
    assert code(r) == "missing_game"


@pytest.mark.parametrize("game", sorted(EMPTY))
def test_board_without_player_is_rejected(game):
    (r,) = ask(mv(game, board=[0] * EMPTY[game]))
    assert code(r) == "missing_player"


def test_go_board_without_player_is_rejected():
    (r,) = ask(mv("go9_cn", board=[0] * 81))
    assert code(r) == "missing_player"


@pytest.mark.parametrize("game", sorted(EMPTY))
def test_stone_parity_decides_side_to_move(game):
    b = [0] * EMPTY[game]
    b[ONE_STONE[game]] = 1
    wrong, right = ask(mv(game, board=b, player=1), mv(game, board=b, player=-1))
    assert code(wrong) == "player_parity_mismatch", wrong
    assert "error" not in right and right["next_player"] == 1, right
    bad = [0] * EMPTY[game]
    bad[ONE_STONE[game]] = -1
    (imp,) = ask(mv(game, board=bad, player=1))
    assert code(imp) == "invalid_board_state", imp


def test_audit_f3_reproduction_is_closed():
    # Audit F3: this position has player -1 to move; v1.0.1 answered as player 1 when 'player' was omitted.
    b = [1, 1, 0, -1, -1, 0, 0, 1, 0]
    missing, wrong, right = ask(
        mv("tictactoe", board=b),
        mv("tictactoe", board=b, player=1),
        mv("tictactoe", board=b, player=-1),
    )
    assert code(missing) == "missing_player"
    assert code(wrong) == "player_parity_mismatch"
    assert right["move"] in (2, 5, 6, 8)


@pytest.mark.parametrize(
    "game,moves,side",
    [
        ("tictactoe", [4], -1),
        ("othello8", [19], -1),
        ("gomoku15_omok", [112], -1),
        ("chess", ["e2e4"], -1),
        ("go9_cn", [40], 2),
    ],
)
def test_explicit_player_must_match_history(game, moves, side):
    other = {-1: 1, 2: 1}[side]
    ok, bad = ask(
        mv(game, moves=moves, player=side), mv(game, moves=moves, player=other)
    )
    (implicit,) = ask(
        mv(game, moves=moves)
    )  # fresh process: no transposition-table carry-over
    assert "error" not in ok, ok
    assert code(bad) == "player_mismatch", bad
    assert implicit["move"] == ok["move"]


def test_chess_rejects_two_position_sources():
    (r,) = ask(
        mv(
            "chess",
            fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            chess960_index=518,
        )
    )
    assert code(r) == "conflicting_fields"


def test_budget_scope_reporting_and_validation():
    virt, wall, req, no_budget, stray_reserve, bad_scope, baseline = ask(
        mv("gomoku7", moves=[24]),
        mv("gomoku7", moves=[24], budget_us=8000, hard_budget=True),
        mv(
            "gomoku7",
            moves=[24],
            budget_us=8000,
            hard_budget=True,
            budget_scope="request",
        ),
        mv("gomoku7", moves=[24], budget_scope="request"),
        mv("gomoku7", moves=[24], budget_us=8000, budget_reserve_us=100),
        mv("gomoku7", moves=[24], budget_us=8000, budget_scope="wall"),
        {
            "cmd": "move",
            "game": "gomoku7",
            "moves": [24],
            "controller_mode": "baseline",
            "budget_scope": "request",
        },
    )
    assert (
        virt["clock"] == "virtual"
        and virt["budget_scope"] == "search"
        and virt["api_version"] == "1.1"
    )
    assert wall["clock"] == "wall" and wall["search_budget_us"] == 8000
    assert req["budget_scope"] == "request" and req["budget_reserve_us"] == 600
    assert 50 <= req["search_budget_us"] <= 8000 - 600
    assert req["request_wall_ms"] >= req["wall_ms"]
    for r in (no_budget, stray_reserve, bad_scope, baseline):
        assert code(r) == "invalid_budget_scope", r


def test_wrong_types_are_errors_not_omissions():
    vp, cfg = ask(
        mv("gomoku7", moves=[24], include_visit_probs="yes"),
        {"cmd": "configure_prod", "lane": 5},
    )
    assert code(vp) == "invalid_field_type"
    assert code(cfg) == "invalid_field_type"


def test_search_scope_default_matches_explicit_search_scope():
    (a,) = ask(mv("othello6", moves=[]))
    (b,) = ask(mv("othello6", moves=[], budget_scope="search"))
    assert a["move"] == b["move"] and a["sims_total"] == b["sims_total"]


def test_setup_position_allows_unreachable_boards_with_explicit_player():
    b = [0] * 225
    for k in range(4):
        b[7 * 15 + 5 + k] = (
            1  # four player-1 stones, none for player -1: unreachable by alternation
        )
    plain, setup, no_player, typed = ask(
        mv("gomoku15_std", board=b, player=-1),
        mv("gomoku15_std", board=b, player=-1, setup_position=True),
        mv("gomoku15_std", board=b, setup_position=True),
        mv("gomoku15_std", board=b, player=-1, setup_position="yes"),
    )
    assert code(plain) == "invalid_board_state"
    assert (
        "error" not in setup and b[setup["move"]] == 0 and setup["next_player"] == 1
    ), setup
    assert code(no_player) == "missing_player"
    assert code(typed) == "invalid_field_type"
