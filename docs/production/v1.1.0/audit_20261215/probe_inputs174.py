#!/usr/bin/env python3
"""Independent malformed-input probes of the downloaded v1.0.1 server binary (2026-12-15 audit).

Each malformed request must come back as an error, never as a move; the well-formed controls must return the only
winning move (2). One request per server process so that a crash cannot hide a later answer. Reads nothing else and
writes one JSON next to this script.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

BIN = sys.argv[1]
BASE = dict(
    cmd="move",
    game="tictactoe",
    board=[1, 1, 0, -1, -1, 0, 0, 0, 0],
    player=1,
    controller_mode="quartz_prod",
    iters=4,
)
good = json.dumps(BASE)
cases = {
    "control_standard": (good, "move2"),
    "control_tab_before_colon": (good.replace('"board":', '"board"\t:'), "move2"),
    "control_newline_spaces": (json.dumps(BASE, indent=1).replace("\n", " "), "move2"),
    "board_as_string": (json.dumps({**BASE, "board": "110-1-10000"}), "error"),
    "board_too_short": (json.dumps({**BASE, "board": BASE["board"][:8]}), "error"),
    "board_value_2": (
        json.dumps({**BASE, "board": [1, 1, 0, -1, -1, 0, 0, 0, 2]}),
        "error",
    ),
    "board_float": (
        json.dumps({**BASE, "board": [1.0, 1, 0, -1, -1, 0, 0, 0, 0.5]}),
        "error",
    ),
    "duplicate_board_key": (good[:-1] + ', "board": [0,0,0,0,0,0,0,0,0]}', "error"),
    "player_zero": (json.dumps({**BASE, "player": 0}), "error"),
    "missing_player": (
        json.dumps({k: v for k, v in BASE.items() if k != "player"}),
        "error",
    ),
    "unknown_game": (json.dumps({**BASE, "game": "tictactoe9"}), "error"),
    "terminal_board": (
        json.dumps({**BASE, "board": [1, 1, 1, -1, -1, 0, 0, 0, 0], "player": -1}),
        "error",
    ),
    "wrong_side_to_move": (
        json.dumps({**BASE, "player": -1, "board": [1, 1, 0, -1, -1, -1, 1, 0, 0]}),
        "any",
    ),
    "trailing_garbage": (good + " x", "error"),
    "negative_iters": (json.dumps({**BASE, "iters": -5}), "error"),
}
out = {}
for name, (req, expect) in cases.items():
    p = subprocess.run(
        [BIN, "--server"],
        input=req + "\n",
        text=True,
        capture_output=True,
        timeout=20,
        env=dict(os.environ, QUARTZ173_PROD="1"),
    )
    lines = [x for x in p.stdout.splitlines() if x.strip()]
    try:
        resp = json.loads(lines[0]) if lines else None
    except json.JSONDecodeError:
        resp = {"unparsable": lines[0][:200]}
    is_error = resp is None or "error" in resp or p.returncode != 0
    move = None if resp is None else resp.get("move")
    if expect == "move2":
        ok = move == 2 and "error" not in (resp or {})
    elif expect == "error":
        ok = is_error and move is None
    else:
        ok = True
    out[name] = {
        "expect": expect,
        "rc": p.returncode,
        "response": resp,
        "stderr_tail": p.stderr[-200:],
        "ok": ok,
    }
Path(__file__).with_name("probe_inputs174.json").write_text(
    json.dumps(out, indent=1) + "\n"
)
for k, v in out.items():
    print(
        ("PASS " if v["ok"] else "FAIL ") + k,
        "rc",
        v["rc"],
        json.dumps(v["response"])[:160],
    )
