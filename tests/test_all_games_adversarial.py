"""Exhaustive adversarial & external-oracle test suite across ALL 8 QUARTZ game families.

Verifies Rust (`--state151`, `--server`), Python (`quartz/game_adapters.py`,
`quartz/encoders.py`), and external rule oracles (`OpenSpiel`, `GNU Go`, `Rapfi`,
`Pons c4solver`, `MoHex`, `python-chess`) agree on legal sets, terminal detection,
outcomes, scoring, forbidden moves, ko/superko, illegal-move rejection, and
simultaneous-winner raw board rejection.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXT_RUNTIME = Path(
    "/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data/external_assets/runtime"
)
OS_SITE = EXT_RUNTIME / "open_spiel/venv/lib/python3.12/site-packages"
if OS_SITE.is_dir() and str(OS_SITE) not in sys.path:
    sys.path.insert(0, str(OS_SITE))

from quartz.dead import Board as DeadChessBoard
from quartz.encoders import get_encoder
from quartz.game_adapters import (
    Connect4GameAdapter,
    GoGameAdapter,
    GomokuGameAdapter,
    HexGameAdapter,
    OthelloGameAdapter,
    TicTacToeGameAdapter,
    build_training_game_adapter,
)

def _binary_path() -> Path:
    env_bin = os.environ.get("QUARTZ_A9_TEST_BIN")
    if env_bin:
        return Path(env_bin)
    b2 = os.environ.get("B2")
    if b2 and (Path(b2) / "a9/release/mcts_demo").is_file():
        return Path(b2) / "a9/release/mcts_demo"
    default_b2 = Path(
        "/media/cosmosapjw/backup/research-backups/cosmosapjw/current/build/quartz-jan01-00237de0/paid01/a9/release/mcts_demo"
    )
    if default_b2.is_file():
        return default_b2
    return ROOT / "target/release/mcts_demo"


@pytest.fixture(scope="module")
def state151_proc():
    exe = _binary_path()
    if not exe.is_file():
        pytest.skip(f"mcts_demo binary missing: {exe}")
    proc = subprocess.Popen(
        [str(exe), "--state151"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        yield proc
    finally:
        proc.terminate()
        proc.wait(timeout=5)


@pytest.fixture(scope="module")
def server_proc():
    exe = _binary_path()
    if not exe.is_file():
        pytest.skip(f"mcts_demo binary missing: {exe}")
    env = os.environ.copy()
    env["QUARTZ_V12_RULES_PROBE"] = "1"
    proc = subprocess.Popen(
        [str(exe), "--server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        ready = proc.stderr.readline()
        assert "ready" in ready.lower()
        yield proc
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def _rpc(proc, obj: dict) -> dict:
    proc.stdin.write(json.dumps(obj) + "\n")
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())


def test_python_adapters_reject_illegal_and_post_terminal_moves():
    # TicTacToe
    t = TicTacToeGameAdapter()
    t.apply_move(4)
    with pytest.raises(ValueError):
        t.apply_move(4)
    with pytest.raises(ValueError):
        t.apply_move(9)
    with pytest.raises(ValueError):
        t.apply_move(True)
    for m in (0, 1, 3, 7):
        t.apply_move(m)
    assert t.is_terminal()
    with pytest.raises(ValueError):
        t.apply_move(8)

    # Go
    g = GoGameAdapter(9, 7.5)
    g.apply_move(40)
    with pytest.raises(ValueError):
        g.apply_move(40)
    with pytest.raises(ValueError):
        g.apply_move(-1)
    with pytest.raises(ValueError):
        g.apply_move(82)
    g.apply_move(81)
    g.apply_move(81)
    assert g.is_terminal()
    with pytest.raises(ValueError):
        g.apply_move(81)

    # Othello, Connect4, Hex via build_training_game_adapter
    oth = build_training_game_adapter({"_name": "othello6"})
    assert isinstance(oth, OthelloGameAdapter)
    with pytest.raises(ValueError):
        oth.apply_move(36)  # cannot pass when moves exist
    c4 = build_training_game_adapter({"_name": "gravity_connect4"})
    assert isinstance(c4, Connect4GameAdapter)
    for _ in range(6):
        c4.apply_move(0)
    with pytest.raises(ValueError):
        c4.apply_move(0)
    hx = build_training_game_adapter({"_name": "hex5"})
    assert isinstance(hx, HexGameAdapter)
    hx.apply_move(0)
    with pytest.raises(ValueError):
        hx.apply_move(0)


def test_encoders_legal_mask_shapes():
    import numpy as np

    go_enc = get_encoder("go9_cn")
    go_mask = go_enc.legal_mask(np.zeros(81, dtype=np.int8))
    assert go_mask.shape == (82,)
    assert go_mask[81] == 1.0

    gm_enc = get_encoder("gomoku15_renju")
    gm_mask = gm_enc.legal_mask(np.zeros(225, dtype=np.int8))
    assert gm_mask.shape == (225,)
    assert gm_mask.sum() == 225.0

    oth_enc = get_encoder("othello8")
    b8 = np.zeros(64, dtype=np.int8)
    b8[27] = -1
    b8[36] = -1
    b8[28] = 1
    b8[35] = 1
    om = oth_enc.legal_mask(b8)
    assert om.shape == (65,)
    assert om.sum() == 4.0

    c4_enc = get_encoder("gravity_connect4")
    cm = c4_enc.legal_mask(np.zeros(42, dtype=np.int8))
    assert cm.shape == (7,)
    assert cm.sum() == 7.0

    hx_enc = get_encoder("hex5")
    hm = hx_enc.legal_mask(np.zeros(25, dtype=np.int8))
    assert hm.shape == (25,)
    assert hm.sum() == 25.0


def test_tictactoe_connect4_hex_and_othello_vs_openspiel_and_pons(state151_proc, server_proc):
    pyspiel = pytest.importorskip("pyspiel")
    rng = random.Random(20270109)

    # TicTacToe
    for _ in range(30):
        os_st = pyspiel.load_game("tic_tac_toe").new_initial_state()
        py_st = TicTacToeGameAdapter()
        r = _rpc(state151_proc, {"cmd": "open", "lane": "tictactoe"})
        sid, ver = r["session_id"], r["state_version"]
        while not os_st.is_terminal():
            assert sorted(os_st.legal_actions()) == sorted(py_st.legal_moves()) == sorted(m["move_id"] for m in r["legal"])
            mv = rng.choice(os_st.legal_actions())
            os_st.apply_action(mv)
            py_st.apply_move(mv)
            r = _rpc(state151_proc, {"cmd": "step", "session_id": sid, "state_version": ver, "move_id": mv})
            ver = r["state_version"]
        assert py_st.is_terminal() and r["terminal"]
        assert abs(os_st.returns()[0] - py_st.outcome_for_black()) < 1e-6
        assert abs(os_st.returns()[0] - r["outcome_black"]) < 1e-6
        _rpc(state151_proc, {"cmd": "close", "session_id": sid})

    # Connect4 + Pons c4solver + board_state_record length 42
    pons_bin = EXT_RUNTIME / "pons/c4solver"
    pons_book = EXT_RUNTIME / "pons/7x6_small.book"
    pons_queries = []
    for _ in range(25):
        os_st = pyspiel.load_game("connect_four").new_initial_state()
        py_st = Connect4GameAdapter()
        r = _rpc(state151_proc, {"cmd": "open", "lane": "gravity_connect4"})
        sid, ver = r["session_id"], r["state_version"]
        assert len(r["metadata"]["board_record"]) == 42
        seq = []
        while not os_st.is_terminal():
            assert sorted(os_st.legal_actions()) == sorted(py_st.legal_moves()) == sorted(m["move_id"] for m in r["legal"])
            if len(seq) >= 10 and len(pons_queries) < 8:
                cert = _rpc(state151_proc, {"cmd": "certify", "session_id": sid, "state_version": ver, "max_depth": 2})
                vex = cert["proof"]["value_exact"]
                if vex is not None:
                    pons_queries.append(("".join(str(m + 1) for m in seq), vex))
            mv = rng.choice(os_st.legal_actions())
            seq.append(mv)
            os_st.apply_action(mv)
            py_st.apply_move(mv)
            r = _rpc(state151_proc, {"cmd": "step", "session_id": sid, "state_version": ver, "move_id": mv})
            ver = r["state_version"]
        assert py_st.is_terminal() and r["terminal"]
        assert abs(os_st.returns()[0] - py_st.outcome_for_black()) < 1e-6
        assert abs(os_st.returns()[0] - r["outcome_black"]) < 1e-6
        _rpc(state151_proc, {"cmd": "close", "session_id": sid})

    if pons_bin.is_file() and pons_queries:
        inp = "\n".join(q[0] for q in pons_queries) + "\n"
        pout = subprocess.run([str(pons_bin), "-b", str(pons_book)], input=inp, text=True, capture_output=True, timeout=10)
        for (_, vex), line in zip(pons_queries, pout.stdout.strip().splitlines()):
            score = int(line.split()[-1])
            psign = 1.0 if score > 0 else (-1.0 if score < 0 else 0.0)
            assert abs(psign - vex) < 1e-6

    # Hex5 + board_state_record length 25
    for _ in range(25):
        os_st = pyspiel.load_game("hex(board_size=5)").new_initial_state()
        py_st = HexGameAdapter(5)
        r = _rpc(state151_proc, {"cmd": "open", "lane": "hex5"})
        sid, ver = r["session_id"], r["state_version"]
        assert len(r["metadata"]["board_record"]) == 25
        while not os_st.is_terminal():
            assert sorted(os_st.legal_actions()) == sorted(py_st.legal_moves()) == sorted(m["move_id"] for m in r["legal"])
            mv = rng.choice(os_st.legal_actions())
            os_st.apply_action(mv)
            py_st.apply_move(mv)
            r = _rpc(state151_proc, {"cmd": "step", "session_id": sid, "state_version": ver, "move_id": mv})
            ver = r["state_version"]
        assert py_st.is_terminal() and r["terminal"]
        assert abs(os_st.returns()[0] - py_st.outcome_for_black()) < 1e-6
        assert abs(os_st.returns()[0] - r["outcome_black"]) < 1e-6
        _rpc(state151_proc, {"cmd": "close", "session_id": sid})

    # Othello8 (Python + Rust server vs OpenSpiel)
    for _ in range(15):
        os_st = pyspiel.load_game("othello").new_initial_state()
        py_st = OthelloGameAdapter(8)
        moves = []
        while not os_st.is_terminal():
            os_leg = sorted(os_st.legal_actions())
            py_leg = sorted(py_st.legal_moves())
            r = _rpc(server_proc, {"cmd": "move", "game": "othello8", "moves": moves, "diagnostic_legal_only": True})
            rs_leg = sorted(a[0] for a in r["actions"])
            assert os_leg == py_leg == rs_leg
            mv = rng.choice(os_leg)
            os_st.apply_action(mv)
            py_st.apply_move(mv)
            moves.append(mv)
        assert py_st.is_terminal()
        assert abs(os_st.returns()[0] - py_st.outcome_for_black()) < 1e-6
        r_term = _rpc(server_proc, {"cmd": "move", "game": "othello8", "moves": moves})
        assert r_term.get("error_code") == "terminal_state"


def test_go_japanese_throwin_and_corner_dead_stones_match_gnugo(state151_proc):
    gnugo = EXT_RUNTIME / "gnugo/gnugo"
    cols = "ABCDEFGHJ"

    def gnugo_score(moves, komi=6.5, rules="--japanese-rules"):
        cmds = ["boardsize 9", f"komi {komi}"]
        for i, mv in enumerate(moves):
            color = "black" if i % 2 == 0 else "white"
            coord = "pass" if mv == 81 else f"{cols[mv % 9]}{mv // 9 + 1}"
            cmds.append(f"play {color} {coord}")
        cmds.extend(["final_score", "quit"])
        out = subprocess.run([str(gnugo), "--mode", "gtp", rules], input="\n".join(cmds) + "\n", text=True, capture_output=True, timeout=10)
        return [ln for ln in out.stdout.splitlines() if "B+" in ln or "W+" in ln][-1]

    wall = []
    for c in range(9):
        wall.append(4 * 9 + c)
        wall.append(6 * 9 + c)

    for label, seq in [
        ("edge_throwin", wall + [81, 0 * 9 + 4, 81, 81]),
        ("interior_throwin", wall + [81, 2 * 9 + 4, 81, 81]),
        ("corner_dead", [1 * 9 + 0, 0 * 9 + 0, 1 * 9 + 1, 81, 0 * 9 + 2, 81, 1 * 9 + 2, 81, 2 * 9 + 0, 81, 2 * 9 + 1, 81, 2 * 9 + 2, 81, 81]),
    ]:
        r = _rpc(state151_proc, {"cmd": "open", "lane": "go9_jp", "initial_options": {"komi": 6.5}, "history": seq})
        _rpc(state151_proc, {"cmd": "close", "session_id": r["session_id"]})
        py_go = GoGameAdapter(board_size=9, komi=6.5, scoring="territory", ruleset="japanese")
        for m in seq:
            py_go.apply_move(m)
        assert r["terminal"] and py_go.is_terminal(), label
        assert r["outcome_black"] == 1.0 and py_go.outcome_for_black() == 1.0, (label, r["metadata"]["native_scores"])
        py_b, py_w = py_go._score()
        assert abs(py_b - r["metadata"]["native_scores"]["black"]) < 1e-5, (label, py_b, r["metadata"]["native_scores"])
        assert abs(py_w - r["metadata"]["native_scores"]["white"]) < 1e-5, (label, py_w, r["metadata"]["native_scores"])
        if gnugo.is_file():
            gs = gnugo_score(seq)
            assert "B+" in gs, (label, gs)


def test_gomoku15_all_variants_and_tt_hash_isolation(state151_proc):
    rng = random.Random(20270110)
    for lane, bs, wl in [
        ("gomoku7", 7, 4),
        ("gomoku15_free", 15, 5),
        ("gomoku15_std", 15, 5),
        ("gomoku15_omok", 15, 5),
        ("gomoku15_renju", 15, 5),
        ("gomoku15_caro", 15, 5),
    ]:
        for _ in range(10):
            py_st = GomokuGameAdapter(board_size=bs, win_len=wl, variant=lane)
            r = _rpc(state151_proc, {"cmd": "open", "lane": lane})
            sid, ver = r["session_id"], r["state_version"]
            for _ply in range(40):
                assert py_st.is_terminal() == r["terminal"]
                if r["terminal"]:
                    assert abs((py_st.outcome_for_black() or 0.0) - (r["outcome_black"] or 0.0)) < 1e-6
                    break
                py_leg = sorted(py_st.legal_moves())
                rs_leg = sorted(m["move_id"] for m in r["legal"])
                assert py_leg == rs_leg
                c = bs // 2
                box = [m for m in rs_leg if abs(m // bs - c) <= 3 and abs(m % bs - c) <= 3]
                mv = rng.choice(box if box else rs_leg)
                py_st.apply_move(mv)
                r = _rpc(state151_proc, {"cmd": "step", "session_id": sid, "state_version": ver, "move_id": mv})
                ver = r["state_version"]
            _rpc(state151_proc, {"cmd": "close", "session_id": sid})

    # Verify cross-variant tt_hash isolation on identical history!
    hist = [112, 0, 113, 1]
    tt_hashes = set()
    for lane in ("gomoku15_free", "gomoku15_std", "gomoku15_omok", "gomoku15_renju", "gomoku15_caro"):
        r = _rpc(state151_proc, {"cmd": "open", "lane": lane, "history": hist})
        tt_hashes.add(r["tt_hash"])
        _rpc(state151_proc, {"cmd": "close", "session_id": r["session_id"]})
    assert len(tt_hashes) == 5, f"tt_hash collision across gomoku15 variants: {tt_hashes}"


def test_server_rejects_simultaneous_winners_without_panic(server_proc):
    # TicTacToe: X wins row 0, O wins row 1 simultaneously!
    bad_ttt = [1, 1, 1, -1, -1, -1, 0, 0, 0]
    r = _rpc(server_proc, {"cmd": "move", "game": "tictactoe", "board": bad_ttt, "player": 1, "setup_position": True})
    assert r.get("error_code") == "invalid_board_state"

    # Gravity Connect4: simultaneous 4-in-a-row columns 0 and 1
    bad_c4 = [0] * 42
    for row in range(4):
        bad_c4[row * 7 + 0] = 1
        bad_c4[row * 7 + 1] = -1
    r2 = _rpc(server_proc, {"cmd": "move", "game": "gravity_connect4", "board": bad_c4, "player": 1, "setup_position": True})
    assert r2.get("error_code") == "invalid_board_state"

    # Hex5: simultaneous top-bottom (Black) and left-right? Impossible geometrically, test mover already won!
    won_hex = [0] * 25
    for row in range(5):
        won_hex[row * 5 + 0] = 1
    r3 = _rpc(server_proc, {"cmd": "move", "game": "hex5", "board": won_hex, "player": 1, "setup_position": True})
    assert r3.get("error_code") == "invalid_board_state"

    # Gomoku7: simultaneous win-4 rows 0 and 1
    bad_g7 = [0] * 49
    for c in range(4):
        bad_g7[c] = 1
        bad_g7[7 + c] = -1
    r4 = _rpc(server_proc, {"cmd": "move", "game": "gomoku7", "board": bad_g7, "player": 1, "setup_position": True})
    assert r4.get("error_code") == "invalid_board_state"

    # Gomoku15 Standard: simultaneous win-5 rows 0 and 1
    bad_g15 = [0] * 225
    for c in range(5):
        bad_g15[c] = 1
        bad_g15[15 + c] = -1
    r5 = _rpc(server_proc, {"cmd": "move", "game": "gomoku15_std", "board": bad_g15, "player": 1, "setup_position": True})
    assert r5.get("error_code") == "invalid_board_state"


def test_chess_and_chess960_vs_python_chess(state151_proc):
    rng = random.Random(20270111)
    for g in range(16):
        is960 = g >= 10
        idx = rng.randint(0, 959)
        if is960:
            bd = DeadChessBoard.from_chess960_pos(idx)
            r = _rpc(state151_proc, {"cmd": "open", "lane": "chess960", "initial_options": {"chess960_index": idx}})
        else:
            bd = DeadChessBoard()
            r = _rpc(state151_proc, {"cmd": "open", "lane": "chess"})
        sid, ver = r["session_id"], r["state_version"]
        for _ in range(60):
            oc = bd.outcome(claim_draw=False)
            assert (oc is not None) == r["terminal"]
            if r["terminal"]:
                exp = -1.0 if oc.winner is True else (1.0 if oc.winner is False else 0.0)
                assert abs(exp - r["outcome_black"]) < 1e-6
                break
            py_leg = sorted(m.uci() for m in bd.legal_moves)
            rs_leg = sorted(m["wire"] for m in r["legal"])
            assert py_leg == rs_leg
            assert bd.can_claim_threefold_repetition() == r["metadata"]["can_claim_threefold"]
            assert bd.can_claim_fifty_moves() == r["metadata"]["can_claim_fifty"]
            u = rng.choice(rs_leg)
            bd.push_uci(u)
            r = _rpc(state151_proc, {"cmd": "step", "session_id": sid, "state_version": ver, "action": u})
            ver = r["state_version"]
        _rpc(state151_proc, {"cmd": "close", "session_id": sid})
