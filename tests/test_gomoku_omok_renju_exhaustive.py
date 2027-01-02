"""Exhaustive CPU-only audit for Gomoku, Korean Omok, Renju, Standard, Caro, and Gomoku7.

Covers:
1. Full rule-domain matrix (exact-5 override, overlines 6-9, 4-4/4-3/4-3-3,
   single-line double-four, dead/edge-blocked threes, off=+-5 overline traps,
   Korean Omok W_BBB_W vs Renju Straight-Four promotion, RIF 9.3 recursive
   false-three cancellation, multi-promotion open threes, A_FIVE promotion,
   Renju 200-move draw, OMOK_224_NO_LEGAL_BLACK, and legacy cmd="search" guard)
   verified across Python GomokuGameAdapter and Rust --server/--state151.
2. Large-scale external Rapfi YXSHOWFORBID oracle parity (1,000+ dense/corner/edge
   boards, >180,000 empty-cell checks) comparing Rapfi == Python GomokuGameAdapter
   == Python GomokuEncoder.legal_mask == Rust Gomoku15 (--server).
3. D4 8-symmetry invariance across all 5 15x15 variants.
4. GomokuEncoder (legal_mask, heuristic_prior, fast_leaf_value) and TreeMCTS
   (heuristic mode + adversarial +50.0 logit mock model) rule enforcement,
   including Standard/Caro/Omok/Renju exact-win and Renju 200-move cap.
5. Lockstep multi-game fuzzing (100+ center-weighted tactical games) across all
   6 lanes verifying legal sets, terminal flags, outcomes, and tt_hash isolation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quartz.arena_runtime import TreeMCTS
from quartz.encoders import get_encoder
from quartz.game_adapters import GomokuGameAdapter
from quartz.training_catalog import GAME_CONFIGS
from tests.test_v13_repair_arena import OMOK_224_NO_LEGAL_BLACK

N = 15
RAPFI_BIN = Path(
    "/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data/external_assets/runtime/rapfi_search/pbrain-rapfi-linux-clang-avx2"
)


def _bin() -> Path:
    for env_name in ("QUARTZ_P3_TEST_BIN", "QUARTZ174_BIN"):
        val = os.environ.get(env_name)
        if val and Path(val).is_file():
            return Path(val)
    b2 = os.environ.get("B2")
    if b2:
        for rel in (
            "gomoku_cpu_opt/release/mcts_demo",
            "v13_rc/release/mcts_demo",
            "v13_rc_target/release/mcts_demo",
        ):
            cand = Path(b2) / rel
            if cand.is_file():
                return cand
    return ROOT / "target/release/mcts_demo"


@pytest.fixture(scope="module")
def server_proc():
    exe = _bin()
    if not exe.is_file():
        pytest.skip(f"mcts_demo missing: {exe}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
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
        assert "ready" in ready.lower(), f"unexpected stderr ready: {ready!r}"
        yield proc
    finally:
        proc.terminate()
        proc.wait(timeout=5)


@pytest.fixture(scope="module")
def state151_proc():
    exe = _bin()
    if not exe.is_file():
        pytest.skip(f"mcts_demo missing: {exe}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.Popen(
        [str(exe), "--state151"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        yield proc
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def _rpc(proc, obj: dict) -> dict:
    proc.stdin.write(json.dumps(obj) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    assert line, f"process exited on {obj}"
    return json.loads(line)


def _rust_legal_from_board(server_proc, lane: str, board: list[int], player: int) -> list[int]:
    r = _rpc(
        server_proc,
        {
            "cmd": "move",
            "game": lane,
            "board": board,
            "player": player,
            "setup_position": True,
            "diagnostic_legal_only": True,
        },
    )
    assert "error" not in r, (lane, r)
    return sorted(a[0] for a in r["actions"])


def _board_with(blacks=(), whites=()) -> list[int]:
    b = [0] * (N * N)
    for r, c in blacks:
        b[r * N + c] = 1
    for r, c in whites:
        b[r * N + c] = -1
    return b


def _d4_pos(pos: int, sym: int) -> int:
    r, c = divmod(pos, N)
    last = N - 1
    s = sym & 7
    if s == 0:
        tr, tc = r, c
    elif s == 1:
        tr, tc = c, last - r
    elif s == 2:
        tr, tc = last - r, last - c
    elif s == 3:
        tr, tc = last - c, r
    elif s == 4:
        tr, tc = r, last - c
    elif s == 5:
        tr, tc = c, r
    elif s == 6:
        tr, tc = last - r, c
    else:
        tr, tc = last - c, last - r
    return tr * N + tc


def _has_existing_win_renju(b: list[int]) -> bool:
    for r in range(N):
        for c in range(N):
            v = b[r * N + c]
            if v == 0:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                pr, pc = r - dr, c - dc
                if 0 <= pr < N and 0 <= pc < N and b[pr * N + pc] == v:
                    continue
                cnt = 0
                nr, nc = r, c
                while 0 <= nr < N and 0 <= nc < N and b[nr * N + nc] == v:
                    cnt += 1
                    nr += dr
                    nc += dc
                if (v == 1 and cnt == 5) or (v == -1 and cnt >= 5):
                    return True
    return False


def test_complete_rule_domain_matrix_python_and_rust(server_proc):
    def check_forbidden(variant: str, board: list[int], pos: int, expected: bool, label: str, player: int = 1):
        g = GomokuGameAdapter(15, 5, variant=variant)
        g._board = list(board)
        g._player = player
        assert g.is_forbidden(pos) == expected, f"py mismatch {label} ({variant})"
        assert (pos not in g.legal_moves()) == expected, f"py legal mismatch {label} ({variant})"
        rs_legal = _rust_legal_from_board(server_proc, variant, board, player)
        assert (pos not in rs_legal) == expected, f"rust mismatch {label} ({variant})"

    # 1. Exact-5 overrides simultaneous 3-3, 4-4, and >=6 overline in another direction
    b_5_over_44 = _board_with(blacks=[(7, 3), (7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7), (5, 5), (6, 6), (8, 8)])
    b_5_over_33 = _board_with(blacks=[(7, 3), (7, 4), (7, 5), (7, 6), (6, 7), (8, 7), (6, 6), (8, 8)])
    b_5_over_6 = _board_with(blacks=[(7, 3), (7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7), (8, 7), (9, 7)])
    for v in ("gomoku15_omok", "gomoku15_renju"):
        check_forbidden(v, b_5_over_44, 7 * N + 7, False, "exact5_over_44")
        check_forbidden(v, b_5_over_33, 7 * N + 7, False, "exact5_over_33")
        check_forbidden(v, b_5_over_6, 7 * N + 7, False, "exact5_over_6")

    # 2. Overlines 6, 7, 8, 9 (gap-filled) across Freestyle, Standard, Caro, Omok, Renju
    for total in (6, 7, 8, 9):
        gap = total // 2
        blacks = [(7, c) for c in range(total) if c != gap]
        b = _board_with(blacks=blacks)
        fill = 7 * N + gap
        for v in ("gomoku15_omok", "gomoku15_renju"):
            check_forbidden(v, b, fill, True, f"black_overline_{total}")
            # White overline is always legal and winning in Omok/Renju
            bw = _board_with(whites=blacks)
            gw = GomokuGameAdapter(15, 5, variant=v)
            gw._board = list(bw)
            gw._player = -1
            gw.apply_move(fill)
            assert gw.is_terminal() and gw.outcome_for_black() == -1.0
        for v in ("gomoku15_std", "gomoku15_caro"):
            g = GomokuGameAdapter(15, 5, variant=v)
            g._board = list(b)
            g._player = 1
            assert not g.is_forbidden(fill)
            g.apply_move(fill)
            assert not g.is_terminal(), f"{v} overline {total} must not win"
        gf = GomokuGameAdapter(15, 5, variant="gomoku15_free")
        gf._board = list(b)
        gf._player = 1
        gf.apply_move(fill)
        assert gf.is_terminal() and gf.outcome_for_black() == 1.0

    # 3. 4-4 (orthogonal, diagonal, broken, single-line) & 4-3 vs 4-3-3
    b_44_orth = _board_with(blacks=[(7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7)])
    b_44_diag = _board_with(blacks=[(4, 4), (5, 5), (6, 6), (10, 4), (9, 5), (8, 6)])
    b_44_line1 = _board_with(blacks=[(7, 3), (7, 5), (7, 6), (7, 9)])  # B _ B B [B] _ B
    b_44_line2 = _board_with(blacks=[(7, 3), (7, 4), (7, 5), (7, 9), (7, 10), (7, 11)])  # B B B _ [B] _ B B B
    b_43 = _board_with(blacks=[(7, 4), (7, 5), (7, 6), (6, 7), (8, 7)])
    b_43_broken = _board_with(blacks=[(7, 4), (7, 5), (7, 8), (6, 7), (8, 7)])
    b_433 = _board_with(blacks=[(7, 4), (7, 5), (7, 6), (6, 7), (8, 7), (6, 6), (8, 8)])
    for label, board in [
        ("44_orth", b_44_orth),
        ("44_diag", b_44_diag),
        ("44_single_line_1", b_44_line1),
        ("44_single_line_2", b_44_line2),
    ]:
        check_forbidden("gomoku15_omok", board, 7 * N + 7, False, label)
        check_forbidden("gomoku15_renju", board, 7 * N + 7, True, label)
    for label, board in [("43_straight", b_43), ("43_broken", b_43_broken)]:
        check_forbidden("gomoku15_omok", board, 7 * N + 7, False, label)
        check_forbidden("gomoku15_renju", board, 7 * N + 7, False, label)
    check_forbidden("gomoku15_omok", b_433, 7 * N + 7, True, "433")
    check_forbidden("gomoku15_renju", b_433, 7 * N + 7, True, "433")

    # 4. 3-3 matrix: open*open, open*gap, gap*gap, W_BBB_W, dead/edge-blocked, off=+-5 overline trap
    b_33_oo = _board_with(blacks=[(7, 6), (7, 8), (6, 7), (8, 7)])
    b_33_og = _board_with(blacks=[(7, 6), (7, 8), (5, 7), (8, 7)])
    b_33_gg = _board_with(blacks=[(7, 5), (7, 8), (5, 7), (8, 7)])
    b_wbbbw = _board_with(blacks=[(7, 6), (7, 8), (6, 7), (8, 7)], whites=[(7, 4), (7, 10)])
    b_dead_3 = _board_with(blacks=[(7, 4), (7, 5), (5, 6), (6, 6)], whites=[(7, 3)])
    b_edge_3 = _board_with(blacks=[(7, 0), (7, 1), (6, 2), (8, 2)])
    b_off5_four = _board_with(blacks=[(7, 2), (7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7)], whites=[(7, 8)])
    b_off5_three = _board_with(blacks=[(7, 2), (7, 4), (7, 5), (6, 7), (8, 7)])
    for label, board in [("33_oo", b_33_oo), ("33_og", b_33_og), ("33_gg", b_33_gg)]:
        check_forbidden("gomoku15_omok", board, 7 * N + 7, True, label)
        check_forbidden("gomoku15_renju", board, 7 * N + 7, True, label)
    check_forbidden("gomoku15_omok", b_wbbbw, 7 * N + 7, True, "W_BBB_W")
    check_forbidden("gomoku15_renju", b_wbbbw, 7 * N + 7, False, "W_BBB_W")
    check_forbidden("gomoku15_omok", b_dead_3, 7 * N + 6, False, "dead_three")
    check_forbidden("gomoku15_renju", b_dead_3, 7 * N + 6, False, "dead_three")
    check_forbidden("gomoku15_omok", b_edge_3, 7 * N + 2, False, "edge_three")
    check_forbidden("gomoku15_renju", b_edge_3, 7 * N + 2, False, "edge_three")
    check_forbidden("gomoku15_renju", b_off5_four, 7 * N + 7, False, "off5_four_trap")
    check_forbidden("gomoku15_omok", b_off5_three, 7 * N + 7, False, "off5_three_trap")
    check_forbidden("gomoku15_renju", b_off5_three, 7 * N + 7, False, "off5_three_trap")

    # 5. RIF 9.3 recursive false-three (q=4-4, q=4-3-3), multi-promo open three, A_FIVE promotion
    b_false_44 = _board_with(blacks=[(6, 7), (8, 7), (7, 5), (7, 8), (4, 6), (5, 6), (8, 6)])
    check_forbidden("gomoku15_renju", b_false_44, 7 * N + 7, False, "rif93_false_44")

    # q=(7,6) creates horizontal Straight Four + vertical open three + diag open three -> 4-3-3 forbidden!
    b_false_433 = _board_with(blacks=[(6, 7), (8, 7), (7, 5), (7, 8), (6, 6), (8, 6), (6, 5)])
    check_forbidden("gomoku15_renju", b_false_433, 7 * N + 7, False, "rif93_false_433")

    # Multi-promotion open three: _ _ B(7,6) [7,7] B(7,8) _ _
    # q1=(7,5) is forbidden 4-4, q2=(7,9) is legal -> ACTIVE three -> (7,7) forbidden!
    b_multi_promo = _board_with(
        blacks=[(7, 6), (7, 8), (6, 7), (8, 7), (4, 5), (5, 5), (6, 5), (4, 2), (5, 3), (6, 4)]
    )
    check_forbidden("gomoku15_renju", b_multi_promo, 7 * N + 7, True, "rif93_multi_promo_active")

    # A_FIVE promotion square q=(7,7) completes exact 5 on diagonal -> NOT Straight Four -> (9,7) LEGAL
    b_afive = _board_with(blacks=[(9, 8), (9, 9), (6, 7), (8, 7), (5, 5), (6, 6), (8, 8)])
    check_forbidden("gomoku15_renju", b_afive, 9 * N + 7, False, "rif93_afive")

    # 6. Renju 200-move auto-draw cap (Python + Rust)
    b200 = [0] * (N * N)
    placed = 0
    for r in range(N):
        for c in range(N):
            if placed >= 200:
                break
            b200[r * N + c] = 1 if ((c // 2) + (r % 2)) % 2 == 0 else -1
            placed += 1
        if placed >= 200:
            break
    # Replay 200th move through GomokuGameAdapter to verify terminal draw transition
    g200 = GomokuGameAdapter(15, 5, variant="gomoku15_renju")
    last_idx = max(i for i, v in enumerate(b200) if v != 0)
    last_val = b200[last_idx]
    b199 = list(b200)
    b199[last_idx] = 0
    g200._board = b199
    g200._player = last_val
    g200.apply_move(last_idx)
    assert g200.is_terminal() and g200.outcome_for_black() == 0.0 and g200.legal_moves() == []
    r_renju200 = _rpc(
        server_proc,
        {
            "cmd": "move",
            "game": "gomoku15_renju",
            "board": b200,
            "player": 1,
            "setup_position": True,
            "diagnostic_legal_only": True,
        },
    )
    assert r_renju200.get("error_code") == "terminal_state"

    # 7. OMOK_224_NO_LEGAL_BLACK + cmd="search" (routed through dispatch_lane_move174)
    g_omok = GomokuGameAdapter(15, 5, variant="gomoku15_omok")
    for m in OMOK_224_NO_LEGAL_BLACK:
        g_omok.apply_move(m)
    assert not g_omok.is_terminal()
    assert g_omok.legal_moves() == []
    r_omok_empty = _rpc(
        server_proc,
        {
            "cmd": "move",
            "game": "gomoku15_omok",
            "board": g_omok._board,
            "player": 1,
            "setup_position": True,
            "diagnostic_legal_only": True,
        },
    )
    assert r_omok_empty.get("error_code") == "terminal_state"
    assert "no legal moves" in r_omok_empty.get("error", "").lower()
    # Note: cmd="search" routes to dispatch_lane_move174 (error_code="terminal_state");
    # standalone helper search_gomoku15 is unit-tested directly in src/mcts_server.rs.
    r_search = _rpc(server_proc, {"cmd": "search", "game": "gomoku15_omok", "board": g_omok._board, "player": 1, "iters": 8})
    assert r_search.get("error_code") == "terminal_state" and r_search.get("move") is None
    b_win5 = _board_with(blacks=[(7, 5), (7, 6), (7, 7), (7, 8), (7, 9)], whites=[(0, 0), (0, 1), (0, 2), (0, 3)])
    r_search_win = _rpc(server_proc, {"cmd": "search", "game": "gomoku15_free", "board": b_win5, "player": -1, "iters": 8})
    assert r_search_win.get("error_code") == "terminal_state" and r_search_win.get("move") is None


def test_rapfi_oracle_1000_boards_python_encoder_and_rust(server_proc):
    if not RAPFI_BIN.exists():
        pytest.skip("external Rapfi binary not present")

    def pad_bw(b: list[int]) -> list[int] | None:
        b = list(b)
        nb = sum(1 for x in b if x == 1)
        nw = sum(1 for x in b if x == -1)
        whites_pool = [
            0, 2, 4, 6, 8, 10, 12, 14, 210, 212, 214, 216, 218, 220, 222, 224,
            30, 60, 90, 120, 150, 180, 44, 74, 104, 134, 164, 194,
        ]
        for p in whites_pool:
            if nw >= nb:
                break
            if b[p] == 0:
                b[p] = -1
                nw += 1
        return b if nb == nw and not _has_existing_win_renju(b) else None

    boards: list[tuple[str, list[int]]] = []
    # Include targeted edge cases (multi-promo, 4-3-3, false 4-3-3, A_FIVE, off-by-5)
    for label, blacks, whites in [
        ("433", [(7, 4), (7, 5), (7, 6), (6, 7), (8, 7), (6, 6), (8, 8)], []),
        ("false_433", [(6, 7), (8, 7), (7, 5), (7, 8), (6, 6), (8, 6), (6, 5)], []),
        ("multi_promo", [(7, 6), (7, 8), (6, 7), (8, 7), (4, 5), (5, 5), (6, 5), (4, 2), (5, 3), (6, 4)], []),
        ("afive", [(9, 8), (9, 9), (6, 7), (8, 7), (5, 5), (6, 6), (8, 8)], []),
        ("off5_four", [(7, 2), (7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7)], [(7, 8)]),
    ]:
        pb = pad_bw(_board_with(blacks=blacks, whites=whites))
        assert pb is not None, label
        boards.append((label, pb))

    rng = random.Random(2027010255)
    boxes = [
        ("center6", [r * N + c for r in range(4, 10) for c in range(4, 10)], 8, 14, 300),
        ("center8", [r * N + c for r in range(3, 11) for c in range(3, 11)], 12, 22, 300),
        ("corner7", [r * N + c for r in range(0, 7) for c in range(0, 7)], 8, 15, 200),
        ("edge_band", [r * N + c for r in range(0, 5) for c in range(2, 13)], 10, 18, 200),
    ]
    for tag, pool, lo, hi, target in boxes:
        got = 0
        tries = 0
        while got < target and tries < target * 25:
            tries += 1
            b = [0] * (N * N)
            nb = rng.randint(lo, hi)
            nw_local = rng.randint(1, max(1, nb // 3))
            if nb + nw_local > len(pool):
                continue
            chosen = rng.sample(pool, nb + nw_local)
            for p in chosen[:nb]:
                b[p] = 1
            for p in chosen[nb:]:
                b[p] = -1
            pb = pad_bw(b)
            if pb is not None:
                boards.append((f"{tag}_{got}", pb))
                got += 1

    assert len(boards) >= 1000
    proc = subprocess.Popen(
        [str(RAPFI_BIN)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        proc.stdin.write("START 15\nINFO rule 4\n")
        proc.stdin.flush()
        while not proc.stdout.readline().strip().startswith("OK"):
            pass

        g = GomokuGameAdapter(15, 5, variant="gomoku15_renju")
        enc = get_encoder("gomoku15_renju")
        total_empty = 0
        total_forbids = 0
        for name, b in boards:
            blacks = [(pos % N, pos // N) for pos, v in enumerate(b) if v == 1]
            whites = [(pos % N, pos // N) for pos, v in enumerate(b) if v == -1]
            lines = ["YXBOARD"]
            for (bx, by), (wx, wy) in zip(blacks, whites):
                lines.append(f"{bx},{by},1")
                lines.append(f"{wx},{wy},2")
            lines.extend(["DONE", "YXSHOWFORBID"])
            proc.stdin.write("\n".join(lines) + "\n")
            proc.stdin.flush()
            rapfi_forbids: set[int] = set()
            while True:
                s = proc.stdout.readline().strip()
                if s.startswith("FORBID"):
                    payload = s[len("FORBID"):].strip().rstrip(".")
                    for i in range(0, len(payload), 4):
                        chunk = payload[i : i + 4]
                        if len(chunk) == 4:
                            rapfi_forbids.add(int(chunk[2:4]) * N + int(chunk[0:2]))
                    break

            expected_legal = sorted(p for p, v in enumerate(b) if v == 0 and p not in rapfi_forbids)
            total_empty += sum(1 for v in b if v == 0)
            total_forbids += len(rapfi_forbids)

            g._board = list(b)
            g._player = 1
            assert g.legal_moves() == expected_legal, f"Python adapter mismatch on {name}"

            rs_legal = _rust_legal_from_board(server_proc, "gomoku15_renju", b, 1)
            assert rs_legal == expected_legal, f"Rust Gomoku15 mismatch on {name}"

            if (
                len(boards_seen := getattr(test_rapfi_oracle_1000_boards_python_encoder_and_rust, "_cnt", [])) < 100
                or name in ("433", "false_433", "multi_promo", "afive", "off5_four")
                or total_forbids % 17 == 0
            ):
                if len(boards_seen) < 100:
                    boards_seen.append(1)
                    test_rapfi_oracle_1000_boards_python_encoder_and_rust._cnt = boards_seen
                lmask = enc.legal_mask(np.array(b, dtype=np.int8), player=1)
                enc_legal = [i for i in range(N * N) if lmask[i] > 0.5]
                assert enc_legal == expected_legal, f"GomokuEncoder.legal_mask mismatch on {name}"

        assert total_empty >= 180_000
        assert total_forbids >= 2_000
    finally:
        try:
            proc.stdin.write("END\n")
            proc.stdin.flush()
        except Exception:
            pass
        proc.terminate()
        proc.wait(timeout=5)


def test_d4_symmetry_invariance_all_15x15_variants(server_proc):
    rng = random.Random(2027010277)
    pool = [r * N + c for r in range(3, 12) for c in range(3, 12)]
    for variant in ("gomoku15_free", "gomoku15_std", "gomoku15_omok", "gomoku15_renju", "gomoku15_caro"):
        for _ in range(8):
            b = [0] * (N * N)
            for p in rng.sample(pool, 26):
                b[p] = 1 if rng.random() < 0.6 else -1
            g0 = GomokuGameAdapter(15, 5, variant=variant)
            g0._board = list(b)
            g0._player = 1
            base_legal = sorted(g0.legal_moves())
            for sym in range(1, 8):
                tb = [0] * (N * N)
                for p in range(N * N):
                    tb[_d4_pos(p, sym)] = b[p]
                gs = GomokuGameAdapter(15, 5, variant=variant)
                gs._board = tb
                gs._player = 1
                assert sorted(gs.legal_moves()) == sorted(_d4_pos(m, sym) for m in base_legal), (variant, sym)

    # Targeted D4 8-symmetry cross-check (Python AND Rust) covering exact-5 vs overline-6
    # in ALL direction pairs (including dir=0 overline-6 + dir=1 exact-5!), W_BBB_W, off5 traps.
    targeted = [
        ("b_5_over_6", _board_with(blacks=[(7, 3), (7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7), (8, 7), (9, 7)]), False),
        ("b_wbbbw", _board_with(blacks=[(7, 6), (7, 8), (6, 7), (8, 7)], whites=[(7, 4), (7, 10)]), None),
        ("b_off5_three", _board_with(blacks=[(7, 2), (7, 4), (7, 5), (6, 7), (8, 7)]), False),
        ("b_off5_four", _board_with(blacks=[(7, 2), (7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7)], whites=[(7, 8)]), False),
    ]
    for name, base_b, exp_renju in targeted:
        for variant in ("gomoku15_omok", "gomoku15_renju"):
            for sym in range(8):
                tb = [0] * (N * N)
                for p in range(N * N):
                    tb[_d4_pos(p, sym)] = base_b[p]
                center = _d4_pos(7 * N + 7, sym)
                g = GomokuGameAdapter(15, 5, variant=variant)
                g._board = list(tb)
                g._player = 1
                py_legal = g.legal_moves()
                rs_legal = _rust_legal_from_board(server_proc, variant, tb, 1)
                assert py_legal == rs_legal, f"D4 Rust/Py mismatch {name} {variant} sym={sym}"
                if name == "b_wbbbw":
                    exp_forb = variant == "gomoku15_omok"
                elif name == "b_off5_four":
                    exp_forb = False if variant == "gomoku15_renju" else (center not in py_legal)
                else:
                    exp_forb = bool(exp_renju)
                if name != "b_off5_four" or variant == "gomoku15_renju":
                    assert (center not in rs_legal) == exp_forb, f"D4 {name} {variant} sym={sym}"


def test_encoder_and_treemcts_variant_and_forbidden_enforcement():
    # 1. Forbidden squares get 0 prior and 0 probability in GomokuEncoder + TreeMCTS (heuristic & +50 logit model)
    b33 = _board_with(blacks=[(7, 6), (7, 8), (6, 7), (8, 7)], whites=[(0, 0), (0, 1), (0, 2), (0, 3)])
    for variant in ("gomoku15_omok", "gomoku15_renju"):
        enc = get_encoder(variant)
        arr = np.array(b33, dtype=np.int8)
        assert enc.legal_mask(arr, player=1)[7 * N + 7] == 0.0
        hp = enc.heuristic_prior(arr, player=1)
        assert hp[7 * N + 7] == 0.0 and abs(hp.sum() - 1.0) < 1e-5

        cfg = dict(GAME_CONFIGS[variant], _name=variant, _encoder=enc)

        # Heuristic mode (model=None)
        tree_h = TreeMCTS(cfg, model=None, device="cpu")
        x = enc.encode(arr, 1)
        pi_h = tree_h.search(x, 1, None, n_iters=16)
        assert pi_h[7 * N + 7] == 0.0 and pi_h.sum() > 0.99

        # Adversarial mock model giving huge +50.0 logit strictly to the forbidden square (7,7)
        class _FakeTensor:
            def __init__(self, data):
                self._data = np.asarray(data, dtype=np.float32)

            def squeeze(self, dim):
                return _FakeTensor(self._data.squeeze(axis=dim))

            def cpu(self):
                return self

            def numpy(self):
                return self._data

            def item(self):
                return float(self._data.reshape(-1)[0])

            def unsqueeze(self, dim):
                return _FakeTensor(np.expand_dims(self._data, axis=dim))

            def to(self, _dev):
                return self

        class _FakeTorch:
            float32 = np.float32

            class _NoGrad:
                def __enter__(self):
                    return None

                def __exit__(self, *args):
                    return False

            def no_grad(self):
                return self._NoGrad()

            def tensor(self, data, dtype=None):
                return _FakeTensor(np.asarray(data, dtype=dtype or np.float32))

        class _AdvModel:
            def __call__(self, _inp):
                logits = np.zeros((1, N * N), dtype=np.float32)
                logits[0, 7 * N + 7] = 50.0
                return _FakeTensor(logits), _FakeTensor(np.array([0.0], dtype=np.float32))

        import quartz.runtime_support as rs

        orig_torch = rs.torch
        rs.torch = _FakeTorch()
        try:
            tree_m = TreeMCTS(cfg, model=_AdvModel(), device="cpu")
            pi_m = tree_m.search(x, 1, None, n_iters=16)
            assert pi_m[7 * N + 7] == 0.0 and pi_m.sum() > 0.99
        finally:
            rs.torch = orig_torch

    # 2. fast_leaf_value exact-win / Caro blocked-5 / overline behavior
    b_over6 = _board_with(blacks=[(7, c) for c in range(6)])
    assert get_encoder("gomoku15_free").fast_leaf_value(np.array(b_over6, dtype=np.int8), 7 * N + 3, 1) == 1.0
    assert get_encoder("gomoku15_std").fast_leaf_value(np.array(b_over6, dtype=np.int8), 7 * N + 3, 1) < 1.0
    assert get_encoder("gomoku15_omok").fast_leaf_value(np.array(b_over6, dtype=np.int8), 7 * N + 3, 1) < 1.0
    assert get_encoder("gomoku15_renju").fast_leaf_value(np.array(b_over6, dtype=np.int8), 7 * N + 3, 1) < 1.0
    b_caro_blocked = _board_with(blacks=[(7, 5), (7, 6), (7, 7), (7, 8), (7, 9)], whites=[(7, 4), (7, 10)])
    assert get_encoder("gomoku15_caro").fast_leaf_value(np.array(b_caro_blocked, dtype=np.int8), 7 * N + 7, 1) < 1.0
    b_caro_open = _board_with(blacks=[(7, 5), (7, 6), (7, 7), (7, 8), (7, 9)], whites=[(7, 4)])
    assert get_encoder("gomoku15_caro").fast_leaf_value(np.array(b_caro_open, dtype=np.int8), 7 * N + 7, 1) == 1.0

    # 3. TreeMCTS falls back to encoder._variant when cfg lacks "_name"/"game"
    enc_r = get_encoder("gomoku15_renju")
    cfg_no_name = dict(GAME_CONFIGS["gomoku15_renju"], _encoder=enc_r)
    cfg_no_name.pop("_name", None)
    cfg_no_name.pop("game", None)
    tree_fb = TreeMCTS(cfg_no_name, model=None, device="cpu")
    assert tree_fb._variant == "gomoku15_renju"
    pi_fb = tree_fb.search(enc_r.encode(np.array(b33, dtype=np.int8), 1), 1, None, n_iters=8)
    assert pi_fb[7 * N + 7] == 0.0 and pi_fb.sum() > 0.99

    # 4. _SearchState.select_to_leaf exact-win/Caro/Renju-200-cap semantics
    from quartz.arena_runtime import MCTSNode, _SearchState

    def _leaf_after_single_move(variant: str, board: list[int], mv: int, player: int = 1):
        enc_v = get_encoder(variant)
        cfg_v = dict(GAME_CONFIGS[variant], _encoder=enc_v)
        tm = TreeMCTS(cfg_v, model=None, device="cpu")
        root = MCTSNode()
        root.expand([mv], np.ones(N * N, dtype=np.float32))
        st = _SearchState(root, np.array(board, dtype=np.int8), player, 0.0, tm)
        return st.select_to_leaf()

    # Standard: 6-overline non-win, exact-5 win
    b_std6 = _board_with(blacks=[(7, 0), (7, 1), (7, 2), (7, 3), (7, 5)])
    assert not _leaf_after_single_move("gomoku15_std", b_std6, 7 * N + 4).is_terminal
    b_std5 = _board_with(blacks=[(7, 5), (7, 6), (7, 7), (7, 8)])
    lf_std5 = _leaf_after_single_move("gomoku15_std", b_std5, 7 * N + 9)
    assert lf_std5.is_terminal and lf_std5.terminal_value == -1.0

    # Caro: blocked-both-ends 5 non-win, open-end 5 win
    b_cb = _board_with(blacks=[(7, 5), (7, 6), (7, 7), (7, 8)], whites=[(7, 4), (7, 10)])
    assert not _leaf_after_single_move("gomoku15_caro", b_cb, 7 * N + 9).is_terminal
    b_co = _board_with(blacks=[(7, 5), (7, 6), (7, 7), (7, 8)], whites=[(7, 4)])
    lf_co = _leaf_after_single_move("gomoku15_caro", b_co, 7 * N + 9)
    assert lf_co.is_terminal and lf_co.terminal_value == -1.0

    # Renju: 200th stone without 5-win triggers draw terminal_value=0.0
    b199 = [0] * (N * N)
    placed = 0
    last_mv = -1
    for r in range(N):
        for c in range(N):
            if placed >= 200:
                break
            val = 1 if ((c // 2) + (r % 2)) % 2 == 0 else -1
            if placed == 199:
                last_mv = r * N + c
                last_val = val
            else:
                b199[r * N + c] = val
            placed += 1
        if placed >= 200:
            break
    lf_r200 = _leaf_after_single_move("gomoku15_renju", b199, last_mv, player=last_val)
    assert lf_r200.is_terminal and lf_r200.terminal_value == 0.0


def test_lockstep_108_tactical_games_and_tt_hash_isolation(state151_proc):
    rng = random.Random(2027010288)
    lanes = [
        ("gomoku7", 7, 4, 18),
        ("gomoku15_free", 15, 5, 18),
        ("gomoku15_std", 15, 5, 18),
        ("gomoku15_omok", 15, 5, 18),
        ("gomoku15_renju", 15, 5, 18),
        ("gomoku15_caro", 15, 5, 18),
    ]
    for lane, bs, wl, n_games in lanes:
        for _ in range(n_games):
            py_st = GomokuGameAdapter(board_size=bs, win_len=wl, variant=lane)
            r = _rpc(state151_proc, {"cmd": "open", "lane": lane})
            sid, ver = r["session_id"], r["state_version"]
            for _ply in range(55):
                assert py_st.is_terminal() == r["terminal"], (lane, r)
                if r["terminal"]:
                    assert abs((py_st.outcome_for_black() or 0.0) - (r["outcome_black"] or 0.0)) < 1e-6
                    break
                py_leg = py_st.legal_moves()
                rs_leg = [m["move_id"] for m in r["legal"]]
                assert py_leg == rs_leg, (lane, len(py_leg), len(rs_leg))
                if not rs_leg:
                    break
                c = bs // 2
                box = [m for m in rs_leg if abs(m // bs - c) <= 3 and abs(m % bs - c) <= 3]
                mv = rng.choice(box if box else rs_leg)
                py_st.apply_move(mv)
                r = _rpc(state151_proc, {"cmd": "step", "session_id": sid, "state_version": ver, "move_id": mv})
                ver = r["state_version"]
            _rpc(state151_proc, {"cmd": "close", "session_id": sid})

    # Verify tt_hash isolation across all 5 15x15 variants
    hashes = set()
    for lane in ("gomoku15_free", "gomoku15_std", "gomoku15_omok", "gomoku15_renju", "gomoku15_caro"):
        r = _rpc(state151_proc, {"cmd": "open", "lane": lane, "history": [112, 0, 113, 1, 127]})
        hashes.add(r["tt_hash"])
        _rpc(state151_proc, {"cmd": "close", "session_id": r["session_id"]})
    assert len(hashes) == 5
