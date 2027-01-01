"""C02: External-process RFC 8259 JSON boundary & 9-lane canonical state validation tests."""

from pathlib import Path
import json
import os
import subprocess
import sys

import pytest

W = Path(__file__).resolve().parents[1]
RUN_BIN = Path(
    os.environ.get(
        "QUARTZ174_BIN",
        "/home/cosmosapjw/quantum/research/quartz_origin174_production_run/target/release/mcts_demo",
    )
)
PROBE_PY = W / "docs/production/origin174/probe_server.py"


def send_server(
    lines: list[str], extra_env: dict | None = None
) -> tuple[int, list[dict]]:
    env = dict(os.environ, QUARTZ173_PROD="1")
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [str(RUN_BIN), "--server"],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        timeout=60,
        env=env,
    )
    out = [json.loads(l) for l in proc.stdout.splitlines() if l.strip()]
    return proc.returncode, out


def test_c02_probe_server_40_green():
    r = subprocess.run(
        [sys.executable, "-B", str(PROBE_PY), str(RUN_BIN), "--repeat", "20"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, f"probe_server failed:\n{r.stdout}\n{r.stderr}"
    assert "invalid_or_wrong 0" in r.stdout


def test_c02_all_9_lanes_rfc8259_whitespace_and_key_reordering():
    reqs = [
        # TicTacToe with pre-colon space, tabs, reordered keys -> forced win 2
        '{"player" \t: 1 , "iters" : 4 , "board" : [1, 1, 0, -1, -1, 0, 0, 0, 0] , "controller_mode" : "quartz_prod" , "game" : "tictactoe" , "cmd" : "move"}',
        # Othello6 via moves history
        '{"cmd" : "move", "game" : "othello6", "moves" : [8], "iters" : 4, "controller_mode" : "quartz_prod"}',
        # Othello8 via moves history
        '{"cmd" : "move", "game" : "othello8", "moves" : [19], "iters" : 4, "controller_mode" : "quartz_prod"}',
        # Gravity Connect4 with valid non-floating board
        json.dumps(
            {
                "cmd": "move",
                "game": "gravity_connect4",
                "board": [1] + [0] * 41,
                "player": -1,
                "iters": 4,
                "controller_mode": "quartz_prod",
            }
        ).replace(":", " : "),
        # Hex5 with non-empty board
        json.dumps(
            {
                "cmd": "move",
                "game": "hex5",
                "board": [1] + [0] * 24,
                "player": -1,
                "iters": 4,
                "controller_mode": "quartz_prod",
            }
        ).replace(":", " : "),
        # Chess with explicit FEN + move history
        '{"cmd" : "move", "game" : "chess", "fen" : "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", "moves" : ["e7e5"], "iters" : 4, "controller_mode" : "quartz_prod"}',
        # Gomoku7 with non-empty board
        json.dumps(
            {
                "cmd": "move",
                "game": "gomoku7",
                "board": [0] * 24 + [1] + [0] * 24,
                "player": -1,
                "iters": 4,
                "controller_mode": "quartz_prod",
            }
        ).replace(":", " : "),
        # Gomoku15 Omok forced block at 114
        json.dumps(
            {
                "cmd": "move",
                "game": "gomoku15_omok",
                "board": [
                    1
                    if i in (0, 2, 4, 109)
                    else (-1 if i in (110, 111, 112, 113) else 0)
                    for i in range(225)
                ],
                "player": 1,
                "iters": 8,
                "controller_mode": "quartz_prod",
            }
        ).replace(":", " : "),
        # Go9 CN with explicit komi & passes=0
        json.dumps(
            {
                "cmd": "move",
                "game": "go9_cn",
                "board": [0] * 81,
                "player": 1,
                "komi": 7.5,
                "passes": 0,
                "iters": 4,
                "controller_mode": "quartz_prod",
            }
        ).replace(":", " : "),
    ]
    rc, resps = send_server(reqs)
    assert rc == 0 and len(resps) == 9, (rc, resps)
    for i, r in enumerate(resps):
        assert "error" not in r and "move" in r, f"lane {i} failed: {r}"
    assert resps[0]["move"] == 2
    assert resps[4]["move"] != 0  # cell 0 occupied on Hex5
    assert resps[6]["move"] != 24  # cell 24 occupied on Gomoku7
    assert resps[7]["move"] == 114  # forced block on Gomoku15


def test_c02_malformed_inputs_rejected_and_server_recovers():
    bad_and_good = [
        # 1. Malformed JSON syntax
        "{bad json",
        # 2. Duplicate JSON key
        '{"cmd":"move","game":"tictactoe","player":1,"player":-1,"iters":4}',
        # 3. Integer overflow in iters
        '{"cmd":"move","game":"tictactoe","iters":99999999999999999999999999}',
        # 4. Wrong board length (must NOT silently fall back to empty board!)
        '{"cmd":"move","game":"tictactoe","board":[1,1,0],"player":1,"iters":4}',
        # 5. Out-of-range cell value
        '{"cmd":"move","game":"tictactoe","board":[9,0,0,0,0,0,0,0,0],"player":1,"iters":4}',
        # 6. Already terminal TicTacToe board (X won top row)
        '{"cmd":"move","game":"tictactoe","board":[1,1,1,-1,-1,0,0,0,0],"player":-1,"iters":4}',
        # 7. Floating Connect4 piece (row 1 occupied above empty row 0)
        json.dumps(
            {
                "cmd": "move",
                "game": "gravity_connect4",
                "board": [0] * 7 + [1] + [0] * 34,
                "player": -1,
                "iters": 4,
            }
        ),
        # 8. Invalid Chess FEN (must NOT silently fall back to starting position!)
        '{"cmd":"move","game":"chess","fen":"not-a-valid-fen","iters":4}',
        # 9. Renju + fair_opening conflict
        '{"cmd":"move","game":"gomoku15_renju","fair_opening":true,"iters":4}',
        # 10. Othello raw board without moves rejected explicitly
        json.dumps(
            {
                "cmd": "move",
                "game": "othello6",
                "board": [0] * 36,
                "player": 1,
                "iters": 4,
            }
        ),
        # 11. Go terminal double pass rejected
        json.dumps(
            {
                "cmd": "move",
                "game": "go9_cn",
                "board": [0] * 81,
                "player": 1,
                "passes": 2,
                "iters": 4,
            }
        ),
        # 12. Recovery check: valid move on the SAME server process succeeds immediately!
        '{"cmd" : "move", "game" : "tictactoe", "board" : [1, 1, 0, -1, -1, 0, 0, 0, 0], "player" : 1, "controller_mode" : "quartz_prod", "iters" : 4}',
    ]
    rc, resps = send_server(bad_and_good)
    assert rc == 0 and len(resps) == 12, (rc, len(resps), resps)
    expected_codes = [
        "invalid_json",
        "invalid_json",
        "invalid_field_type",
        "invalid_board_length",
        "invalid_board_value",
        "terminal_state",
        "invalid_board_state",
        "invalid_fen",
        "renju_fair_opening_incompatible",
        "unsupported_raw_board_use_moves",
        "terminal_state",
    ]
    for idx, code in enumerate(expected_codes):
        assert "error" in resps[idx] and "move" not in resps[idx], (idx, resps[idx])
        assert resps[idx].get("error_code") == code, (idx, code, resps[idx])
    # Final recovery request succeeded with forced move 2!
    assert resps[11].get("move") == 2 and "error" not in resps[11]
