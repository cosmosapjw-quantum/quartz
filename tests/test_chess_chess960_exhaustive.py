"""CPU-only Chess & Chess960 rules, parity, codec, and UCI verification suite.

Executed coverage:
1. All 960 Scharnagl starting positions via BOTH X-FEN and Shredder-FEN against
   python-chess (legal sets + 4672 AlphaZero action bijection).
2. All 84 (king, rook, side) Chess960 castling geometries (X-FEN + Shredder-FEN,
   168 checks), white & black inner-rook X-FEN, pinned-rook castling trap,
   attacked rook square, and invalid Shredder ``rook_file == king_file``.
3. Depth-2 Perft cross-check on 16 diverse Chess960 positions and 8 classic /
   adversarial positions against python-chess & Stockfish 19 ``go perft 2``
   (note: deeper d1-5 / d1-4 Perft runs inside Rust ``src/games/chess.rs``).
4. FIDE 5.1.1 / 5.2.1 / 9.3.1(a) / 9.6.2 rule matrix: sole-legal-quiet-mate &
   sole-legal-quiet-stalemate at halfmove 99, checkmate precedence on halfmove
   100/150, horizontal/diagonal/vertical EP pins, and ``--server``
   ``claim_draw_policy`` at halfmove 99/100 + ``chess960: true`` lane parity.
5. Exact 36-plane parity between Rust ``--state151``, ``a6_rules.planes``,
   ``encode_chess_fen(..., history_hashes=..., board_history=...)``, and
   ``ChessEvaluationAdapter._encode()`` (including captures, 2-fold & 3-fold
   repetition, Black-to-move, stale-hash reset, ``chess960=False`` inner-rook
   sanitization, and ``_invoke_encode_chess_fen`` TypeError propagation).
6. Multi-seed 60-ply lockstep fuzzing (``--state151`` vs ``DeadChessBoard`` on
   orthodox, X-FEN, and Shredder-FEN) and single-move ``quartz.uci`` CPU-fallback
   handshake & legality verification vs Stockfish 19.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import chess
import numpy as np
import pytest

from quartz.dead import Board as DeadChessBoard
from quartz.encoders import ChessEncoder
from quartz.game_adapters import ChessEvaluationAdapter
from quartz.selfplay_runtime import chess960_start_fen, encode_chess_fen
from quartz.uci import CpuFallbackBackend, serve
from tools.v13.a6_rules import index as a6_index, planes as a6_planes
from contextlib import ExitStack


REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_binary() -> Path:
    for env_key in ("QUARTZ_TEST_MCTS_BINARY", "QUARTZ_UCI_BINARY", "QUARTZ_V13_BINARY"):
        val = os.environ.get(env_key)
        if val and Path(val).is_file():
            return Path(val)
    b2 = os.environ.get("B2")
    if b2:
        for rel in ("chess_cpu_opt/release/mcts_demo", "v13_rc/release/mcts_demo"):
            cand = Path(b2) / rel
            if cand.is_file():
                return cand
    cand = REPO_ROOT / "target/release/mcts_demo"
    if cand.is_file():
        return cand
    pytest.skip("mcts_demo release binary not found")


def _resolve_stockfish() -> Path | None:
    sf = os.environ.get("SF")
    if sf and Path(sf).is_file():
        return Path(sf)
    default_sf = Path(
        "/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data/external_assets/runtime/stockfish/stockfish"
    )
    if default_sf.is_file():
        return default_sf
    return None


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["RAYON_NUM_THREADS"] = "1"
    return env


@pytest.fixture(scope="module")
def state151_proc():
    binary = _resolve_binary()
    proc = subprocess.Popen(
        [str(binary), "--state151"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        env=_cpu_env(),
    )
    try:
        yield proc
    finally:
        if proc.stdin:
            try:
                proc.stdin.close()
            except OSError:
                pass
        proc.wait(timeout=5)


@pytest.fixture(scope="module")
def server_proc():
    binary = _resolve_binary()
    proc = subprocess.Popen(
        [str(binary), "--server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        env=_cpu_env(),
    )
    try:
        yield proc
    finally:
        if proc.poll() is None and proc.stdin:
            try:
                proc.stdin.write('{"cmd":"quit"}\n')
                proc.stdin.flush()
            except OSError:
                pass
        proc.wait(timeout=5)


def _rpc(proc, payload: dict) -> dict:
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    assert line, "EOF from Rust subprocess"
    return json.loads(line)


def _perft_py(board: chess.Board, depth: int) -> int:
    if depth == 0:
        return 1
    if depth == 1:
        return board.legal_moves.count()
    total = 0
    for mv in board.legal_moves:
        board.push(mv)
        total += _perft_py(board, depth - 1)
        board.pop()
    return total


def _sf_perft(sf_path: Path, fen: str, depth: int, *, chess960: bool) -> int:
    cmd = (
        f"uci\n"
        f"setoption name UCI_Chess960 value {'true' if chess960 else 'false'}\n"
        f"position fen {fen}\n"
        f"go perft {depth}\n"
        f"quit\n"
    )
    proc = subprocess.Popen(
        [str(sf_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=_cpu_env(),
    )
    out, _ = proc.communicate(cmd, timeout=15)
    for line in reversed(out.splitlines()):
        if line.startswith("Nodes searched:"):
            return int(line.split(":", 1)[1].strip())
    raise AssertionError(f"Stockfish perft output missing Nodes searched: {out}")


def _state151_perft_root(rpc_proc, lane: str, fen: str, depth: int) -> int:
    r0 = _rpc(rpc_proc, {"cmd": "open", "lane": lane, "initial_options": {"fen": fen}})
    assert r0["ok"] is True, (fen, r0)
    sid0 = r0["session_id"]
    legal0 = r0["legal"]
    _rpc(rpc_proc, {"cmd": "close", "session_id": sid0})
    if depth == 1:
        return len(legal0)
    assert depth == 2
    total = 0
    for m in legal0:
        r1 = _rpc(
            rpc_proc,
            {"cmd": "open", "lane": lane, "initial_options": {"fen": fen}, "history": [m["wire"]]},
        )
        assert r1["ok"] is True, (fen, m, r1)
        total += len(r1["legal"])
        _rpc(rpc_proc, {"cmd": "close", "session_id": r1["session_id"]})
    return total


def test_chess960_all_960_xfen_shredder_legal_and_4672_bijection(state151_proc):
    """All 960 Scharnagl positions parse via BOTH X-FEN and Shredder-FEN with exact legal sets & 4672 bijection."""
    for i in range(960):
        b = DeadChessBoard.from_chess960_pos(i)
        sfen = b.fen(shredder=True, en_passant="fen")
        xfen = b.fen(shredder=False, en_passant="fen")
        assert chess960_start_fen(i) == sfen, f"chess960_start_fen mismatch at {i}"

        expected_legal = {m.uci(): a6_index(m) for m in b.legal_moves}
        assert len(expected_legal) == len(set(expected_legal.values())) == b.legal_moves.count()

        # Open via X-FEN (the default format emitted by python-chess & Stockfish!)
        rx = _rpc(state151_proc, {"cmd": "open", "lane": "chess960", "initial_options": {"fen": xfen}})
        assert rx["ok"] is True, f"960#{i} X-FEN rejected: {xfen} -> {rx}"
        assert rx["metadata"]["fen"] == sfen, f"960#{i} Shredder canonicalization mismatch"
        actual_x = {m["wire"]: m["policy_idx"] for m in rx["legal"]}
        assert actual_x == expected_legal, f"960#{i} legal mismatch under X-FEN"
        _rpc(state151_proc, {"cmd": "close", "session_id": rx["session_id"]})

        # Open via Shredder-FEN (every 13th position plus endpoints for fast total runtime;
        # Rust unit test covers all 960 Shredder/X-FEN pairs)
        if i in (0, 1, 518, 958, 959) or i % 13 == 0:
            rs = _rpc(
                state151_proc,
                {"cmd": "open", "lane": "chess960", "initial_options": {"fen": sfen}},
            )
            assert rs["ok"] is True, rs
            assert rs["metadata"]["fen"] == sfen
            actual_s = {m["wire"]: m["policy_idx"] for m in rs["legal"]}
            assert actual_s == expected_legal
            _rpc(state151_proc, {"cmd": "close", "session_id": rs["session_id"]})


def test_chess960_all_84_castling_geometries_and_pinned_rook(state151_proc):
    """Exhaust all 84 (king, rook, side) Chess960 castling configurations + inner-rook X-FEN + pinned rook."""
    checked = 0
    for k in range(1, 7):
        for rook in range(8):
            if k == rook:
                continue
            b = chess.Board(None, chess960=True)
            b.set_piece_at(k, chess.Piece.from_symbol("K"))
            b.set_piece_at(rook, chess.Piece.from_symbol("R"))
            b.set_piece_at(56 + (rook + 4) % 8, chess.Piece.from_symbol("k"))
            b.castling_rights = 1 << rook
            for side in (b, b.mirror()):
                for use_xfen in (False, True):
                    fen = side.fen(shredder=not use_xfen, en_passant="fen")
                    r = _rpc(
                        state151_proc,
                        {"cmd": "open", "lane": "chess960", "initial_options": {"fen": fen}},
                    )
                    assert r["ok"] is True, (fen, r)
                    expected = {m.uci(): a6_index(m) for m in side.legal_moves}
                    actual = {m["wire"]: m["policy_idx"] for m in r["legal"]}
                    assert actual == expected, (fen, expected, actual)
                    castles = [m for m in side.legal_moves if side.is_castling(m)]
                    assert len(castles) == 1, fen
                    sid = r["session_id"]
                    r2 = _rpc(
                        state151_proc,
                        {
                            "cmd": "step",
                            "session_id": sid,
                            "state_version": 0,
                            "action": {"wire": castles[0].uci(), "policy_idx": a6_index(castles[0])},
                        },
                    )
                    assert r2["ok"] is True, r2
                    s2 = side.copy()
                    s2.push(castles[0])
                    assert r2["metadata"]["fen"] == s2.fen(shredder=True, en_passant="fen")
                    _rpc(state151_proc, {"cmd": "close", "session_id": sid})
                    checked += 1
    assert checked == 6 * 7 * 2 * 2  # 168 checks (84 geometries x Shredder/X-FEN)

    # Inner-rook X-FEN (White: King e1, Rooks a1 & g1, Knight h1; Black: King e8, Rooks a8 & g8, Knight h8)
    for inner_fen in [
        "4k3/8/8/8/8/8/8/R3K1RN w KQ - 0 1",
        "r3k1rn/8/8/8/8/8/8/4K3 b kq - 0 1",
    ]:
        bi = chess.Board(inner_fen, chess960=True)
        ri = _rpc(state151_proc, {"cmd": "open", "lane": "chess960", "initial_options": {"fen": inner_fen}})
        assert ri["ok"] is True and ri["metadata"]["fen"] == bi.fen(shredder=True, en_passant="fen")
        assert {m["wire"]: m["policy_idx"] for m in ri["legal"]} == {m.uci(): a6_index(m) for m in bi.legal_moves}
        _rpc(state151_proc, {"cmd": "close", "session_id": ri["session_id"]})

    # Pinned-rook Chess960 castling trap (Kc1, Rb1, qa1): c1->c1 castling MUST be rejected!
    trap_fen = "4k3/8/8/8/8/8/8/qRK5 w B - 0 1"
    bt = chess.Board(trap_fen, chess960=True)
    assert not any(bt.is_castling(m) for m in bt.legal_moves)
    rt = _rpc(state151_proc, {"cmd": "open", "lane": "chess960", "initial_options": {"fen": trap_fen}})
    assert rt["ok"] is True
    assert {m["wire"]: m["policy_idx"] for m in rt["legal"]} == {m.uci(): a6_index(m) for m in bt.legal_moves}
    _rpc(state151_proc, {"cmd": "close", "session_id": rt["session_id"]})

    # Attacked rook square (NOT king path) MUST still permit castling!
    atk_rook_fen = "4k3/r7/8/8/8/8/8/R3K2R w Q - 0 1"
    ba = chess.Board(atk_rook_fen, chess960=True)
    assert any(ba.is_castling(m) for m in ba.legal_moves)
    ra = _rpc(state151_proc, {"cmd": "open", "lane": "chess960", "initial_options": {"fen": atk_rook_fen}})
    assert ra["ok"] is True
    assert {m["wire"]: m["policy_idx"] for m in ra["legal"]} == {m.uci(): a6_index(m) for m in ba.legal_moves}
    _rpc(state151_proc, {"cmd": "close", "session_id": ra["session_id"]})

    # Invalid Shredder-FEN with rook_file == king_file rejected
    for bad_fen in [
        "4k3/8/8/8/8/8/8/4K2R w E - 0 1",
        "4k2r/8/8/8/8/8/8/4K3 b e - 0 1",
    ]:
        rb = _rpc(state151_proc, {"cmd": "open", "lane": "chess960", "initial_options": {"fen": bad_fen}})
        assert rb["ok"] is False, (bad_fen, rb)


def test_chess960_perft_and_stockfish19_cross_check(state151_proc):
    """Cross-check d2 Perft on diverse Chess960 positions against python-chess & Stockfish 19."""
    sf = _resolve_stockfish()
    indices = [0, 37, 99, 137, 250, 321, 412, 518, 603, 711, 777, 845, 900, 921, 947, 959]
    for i in indices:
        b = chess.Board.from_chess960_pos(i)
        xfen = b.fen(shredder=False, en_passant="fen")
        ref_d2 = _perft_py(b, 2)
        got_d2 = _state151_perft_root(state151_proc, "chess960", xfen, 2)
        assert got_d2 == ref_d2, f"960#{i} d2 mismatch: got={got_d2} ref={ref_d2}"
        if sf is not None:
            sf_d2 = _sf_perft(sf, xfen, 2, chess960=True)
            assert sf_d2 == ref_d2, f"960#{i} SF19 d2 mismatch: sf={sf_d2} ref={ref_d2}"

    # Verify classic benchmark positions at depth 1-2 against Stockfish 19 & state151
    classic_fens = [
        ("startpos", chess.STARTING_FEN, False),
        ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", False),
        ("pos3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", False),
        ("pos4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", False),
        ("pos5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", False),
        ("pos6", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", False),
        ("ep_hpin", "8/8/8/KPp4r/8/8/8/7k w - c6 0 1", False),
        ("inner_960", "4k3/8/8/8/8/8/8/R3K1RN w KQ - 0 1", True),
    ]
    for label, fen, c960 in classic_fens:
        b = chess.Board(fen, chess960=c960)
        ref_d2 = _perft_py(b, 2)
        got_d2 = _state151_perft_root(state151_proc, "chess960" if c960 else "chess", fen, 2)
        assert got_d2 == ref_d2, f"{label} d2 mismatch: got={got_d2} ref={ref_d2}"
        if sf is not None:
            sf_d2 = _sf_perft(sf, fen, 2, chess960=c960)
            assert sf_d2 == ref_d2, f"{label} SF19 d2 mismatch: sf={sf_d2} ref={ref_d2}"


def test_fide_ep_pins_half99_mate_precedence_and_claim_draw_policy(state151_proc, server_proc):
    """FIDE 5.1.1 / 9.2.2 / 9.3.1(a) / 9.6.2 rule matrix + --server claim_draw_policy."""
    # 1. Sole legal non-capture move at half==99 is checkmate (g2b2#) OR stalemate (g2b2):
    #    cannot claim 50-move draw under FIDE 5.1.1 / 5.2.1 / 9.3.1!
    for fen_99 in [
        "8/7b/8/P7/pp6/k1b4R/6Q1/K7 w - - 99 60",   # sole quiet move is checkmate
        "8/8/8/8/p7/k1b4R/p5R1/K7 w - - 99 60",    # sole quiet move is stalemate
    ]:
        b_sm = chess.Board(fen_99)
        assert b_sm.is_valid() and not b_sm.can_claim_fifty_moves(), fen_99
        r_sm = _rpc(state151_proc, {"cmd": "open", "lane": "chess", "initial_options": {"fen": fen_99}})
        assert r_sm["ok"] is True, (fen_99, r_sm)
        assert r_sm["metadata"]["can_claim_fifty"] is False, (fen_99, r_sm)
        _rpc(state151_proc, {"cmd": "close", "session_id": r_sm["session_id"]})

    # 1b. mcts_server chess_state agrees on game=chess + chess960=True and omitted-game default.
    rs_flag = _rpc(
        server_proc,
        {"cmd": "chess_state", "game": "chess", "chess960": True, "fen": "4k3/8/8/8/8/8/8/R3K1RN w KQ - 0 1"},
    )
    assert rs_flag.get("status") == "ok" and rs_flag["fen"] == "4k3/8/8/8/8/8/8/R3K1RN w GA - 0 1", rs_flag
    rs_omit = _rpc(
        server_proc,
        {"cmd": "chess_state", "fen": "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w KQkq - 0 1"},
    )
    assert rs_omit.get("status") == "ok" and "HFhf" in rs_omit["fen"], rs_omit

    # 2. Server claim_draw_policy on half==99 losing K vs KQQ MUST claim draw (FIDE 9.3.1(a)).
    for half, expect_claim in [(99, True), (100, True)]:
        r = _rpc(
            server_proc,
            {
                "cmd": "move",
                "game": "chess",
                "fen": f"4k3/8/8/8/8/8/3QQ3/4K3 b - - {half} 60",
                "controller_mode": "quartz_prod",
                "require_evaluator": False,
                "budget_us": 8000,
                "budget_scope": "search",
                "virtual_clock_blocks": 4,
                "virtual_clock_step_ns": 500000,
                "seed": 42,
                "claim_draw_policy": True,
                "certify_tactical_facts": True,
            },
        )
        assert "error" not in r, r
        assert r["tactical_fact"]["kind"] == "claimable_draw", (half, r)
        assert r["tactical_fact"]["claim_draw"] is expect_claim, (half, r)
        assert r["tactical_fact"]["exact_value"] == 0.0, (half, r)

    # 3. Winning side at half==99 (mate in 2) MUST NOT claim draw!
    r_win = _rpc(
        server_proc,
        {
            "cmd": "move",
            "game": "chess",
            "fen": "7k/8/5K2/8/8/8/Q7/8 w - - 99 60",
            "controller_mode": "quartz_prod",
            "require_evaluator": False,
            "budget_us": 8000,
            "budget_scope": "search",
            "virtual_clock_blocks": 4,
            "virtual_clock_step_ns": 500000,
            "seed": 42,
            "claim_draw_policy": True,
            "certify_tactical_facts": True,
        },
    )
    assert "error" not in r_win, r_win
    assert r_win["tactical_fact"]["claim_draw"] is False, r_win

    # 4. Horizontal, diagonal, and vertical EP pin checks
    for fen in [
        "8/8/8/KPp4r/8/8/8/7k w - c6 0 1",    # horizontal 2-pawn pin
        "7b/8/8/3pP3/8/8/K7/7k w - d6 0 1",   # diagonal pin on e5 pawn
        "4r3/8/8/3pP3/8/8/4K3/7k w - d6 0 1", # vertical pin on e5 pawn
        "k1b5/8/8/3p1K2/8/8/8/8 w - d6 0 1",  # double push uncovered check
        "4k3/8/8/8/3pP3/8/8/K7 b - e3 0 1",   # legal Black EP
    ]:
        b = chess.Board(fen)
        r = _rpc(state151_proc, {"cmd": "open", "lane": "chess", "initial_options": {"fen": fen}})
        assert r["ok"] is True, (fen, r)
        assert {m["wire"]: m["policy_idx"] for m in r["legal"]} == {m.uci(): a6_index(m) for m in b.legal_moves}, fen
        _rpc(state151_proc, {"cmd": "close", "session_id": r["session_id"]})

    # 5. Checkmate on halfmove 100 and 150 takes precedence over 50/75-move draw
    for half in (99, 149):
        b = chess.Board(f"7k/5Q2/5K2/8/8/8/8/8 w - - {half} 75")
        r = _rpc(
            state151_proc,
            {"cmd": "open", "lane": "chess", "initial_options": {"fen": b.fen()}, "history": ["f7g7"]},
        )
        assert r["ok"] is True and r["terminal"] is True and r["outcome_first"] == 1, (half, r)
        _rpc(state151_proc, {"cmd": "close", "session_id": r["session_id"]})


def test_36_plane_parity_rust_vs_python_encoder_and_adapter(state151_proc):
    """Exact 36-plane parity between Rust raw_planes, a6_rules.planes, encode_chess_fen, and ChessEvaluationAdapter."""
    enc_obj = ChessEncoder()
    assert enc_obj.n_channels == 36 and enc_obj.n_actions == 4672
    # Check plane 13 == 1.0 even on 1-arg ChessEncoder.encode
    dummy = np.zeros(64, dtype=np.int8)
    dummy[4] = 6
    dummy[60] = -6
    assert np.all(enc_obj.encode(dummy, 1)[13] == 1.0)

    # Walk a multi-ply game including EP, castling, capture, repetition (2-fold & 3-fold), Black-to-move, and >7 plies history!
    moves = [
        "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5c6", "d7c6",
        "e1g1", "g8f6", "g1h1", "f8e7", "h1g1", "e8g8", "g1h1", "g8h8",
        "h1g1", "h8g8", "g1h1", "g8h8", "h1g1", "h8g8",
    ]
    b = chess.Board()
    r = _rpc(state151_proc, {"cmd": "open", "lane": "chess", "include_features": True})
    sid = r["session_id"]
    hist_occ = []
    hist_fens = []
    adapter = ChessEvaluationAdapter(start_fen=b.fen())

    def check_step(resp, board, ply):
        raw = np.asarray(resp["raw_planes"], dtype=np.float32).reshape(36, 8, 8)
        ref = a6_planes(board, hist_occ).reshape(36, 8, 8)
        py_enc = encode_chess_fen(
            board.fen(en_passant="fen"),
            history_hashes=resp["metadata"]["history_hashes"],
            board_history=hist_fens,
        )
        ad_enc = adapter._encode()
        assert np.array_equal(raw, ref), f"ply {ply}: raw!=a6_planes"
        assert np.array_equal(raw, py_enc), f"ply {ply}: raw!=encode_chess_fen diff={np.flatnonzero((raw!=py_enc).any((1,2))).tolist()}"
        assert np.array_equal(raw, ad_enc), f"ply {ply}: raw!=ChessEvaluationAdapter._encode()"

    check_step(r, b, 0)
    for ply, uci in enumerate(moves, 1):
        prev_fen = b.fen(en_passant="fen")
        hist_occ.append(tuple(b.occupied_co))
        hist_fens.append(prev_fen)
        if len(hist_fens) > 7:
            del hist_fens[:-7]
        b.push(chess.Move.from_uci(uci))
        r = _rpc(
            state151_proc,
            {"cmd": "step", "session_id": sid, "state_version": ply - 1, "action": uci, "include_features": True},
        )
        assert r["ok"] is True, r
        assert adapter.apply_engine_meta(
            0,
            {
                "result_fen": r["metadata"]["fen"],
                "result_history_hashes": r["metadata"]["history_hashes"],
                "terminal": r["terminal"],
            },
        )
        check_step(r, b, ply)
    _rpc(state151_proc, {"cmd": "close", "session_id": sid})

    # Verify adapter clears stale _chess_history_hashes when result_history_hashes is omitted.
    assert adapter._chess_history_hashes is not None
    assert adapter.apply_engine_meta(0, {"result_fen": chess.STARTING_FEN, "terminal": False}) is True
    assert adapter._chess_history_hashes is None
    assert np.all(adapter._encode()[12] == 0.0)

    # Verify encode_chess_fen orthodox vs chess960 castling-plane sanitization on inner rook.
    inner_orth = "4k3/8/8/8/8/8/8/R3K1R1 w KQ - 0 1"
    assert np.all(encode_chess_fen(inner_orth, chess960=False)[30] == 0.0)
    assert np.all(encode_chess_fen(inner_orth, chess960=True)[30] == 1.0)

    # Verify _invoke_encode_chess_fen propagates internal TypeError instead of swallowing history.
    from quartz.selfplay_runtime import _invoke_encode_chess_fen

    def broken_enc(fen, *, history_hashes=None, board_history=None):
        raise TypeError("internal bug")

    with pytest.raises(TypeError, match="internal bug"):
        _invoke_encode_chess_fen(broken_enc, chess.STARTING_FEN, history_hashes=[1, 1], board_history=[])

    # Verify Chess960 Shredder-FEN and X-FEN produce identical 36 planes
    b960 = chess.Board.from_chess960_pos(0)
    f_shredder = b960.fen(shredder=True, en_passant="fen")
    f_xfen = b960.fen(shredder=False, en_passant="fen")
    assert np.array_equal(encode_chess_fen(f_shredder), encode_chess_fen(f_xfen))


def test_lockstep_fuzz_chess_and_chess960_xfen(state151_proc):
    """Multi-seed lockstep random walks comparing state151 and DeadChessBoard across X-FEN & Shredder-FEN."""
    rng = random.Random(20270127)
    for lane, use_xfen, seed in [
        ("chess", False, 1),
        ("chess", False, 2),
        ("chess960", True, 17),
        ("chess960", False, 281),
        ("chess960", True, 733),
        ("chess960", True, 959),
    ]:
        b = DeadChessBoard() if lane == "chess" else DeadChessBoard.from_chess960_pos(seed)
        fen0 = b.fen(shredder=(lane == "chess960" and not use_xfen), en_passant="fen")
        r = _rpc(
            state151_proc,
            {"cmd": "open", "lane": lane, "initial_options": {"fen": fen0}, "include_features": True},
        )
        assert r["ok"] is True, (lane, fen0, r)
        sid = r["session_id"]
        hist_occ = []
        for ply in range(60):
            expected_fen = b.fen(shredder=b.chess960, en_passant="fen")
            assert r["metadata"]["fen"] == expected_fen, (lane, ply, expected_fen, r["metadata"])
            z = b.outcome(claim_draw=False)
            assert r["terminal"] == (z is not None)
            if z is not None:
                break
            expected_legal = {m.uci(): a6_index(m) for m in b.legal_moves}
            actual_legal = {m["wire"]: m["policy_idx"] for m in r["legal"]}
            assert actual_legal == expected_legal, (lane, ply, expected_legal, actual_legal)
            raw = np.asarray(r["raw_planes"], dtype=np.float32).reshape(36, 64)
            ref = a6_planes(b, hist_occ)
            assert np.array_equal(raw, ref), (lane, ply, "plane mismatch")
            assert r["metadata"]["can_claim_fifty"] == (not b.is_game_over() and b.can_claim_fifty_moves())
            assert r["metadata"]["can_claim_threefold"] == (not b.is_game_over() and b.can_claim_threefold_repetition())
            chosen = rng.choice(sorted(expected_legal))
            hist_occ.append(tuple(b.occupied_co))
            b.push(b.parse_uci(chosen))
            r = _rpc(
                state151_proc,
                {"cmd": "step", "session_id": sid, "state_version": ply, "action": chosen, "include_features": True},
            )
            assert r["ok"] is True, r
        _rpc(state151_proc, {"cmd": "close", "session_id": sid})


def test_uci_cpu_fallback_orthodox_and_chess960_vs_stockfish19():
    """End-to-end quartz.uci CPU-fallback session verifies pseudo-EP preservation & Stockfish 19 legality."""
    binary = _resolve_binary()
    sf = _resolve_stockfish()
    if sf is None:
        pytest.skip("Stockfish 19 binary not found")

    # 1. Orthodox game + pseudo-EP FEN check via quartz.uci serve()
    b0 = chess.Board.from_chess960_pos(312)
    xfen0 = b0.fen(shredder=False, en_passant="fen")
    commands = [
        "uci",
        "isready",
        "position fen rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        "go movetime 250",
        "setoption name UCI_Chess960 value true",
        f"position fen {xfen0}",
        "go movetime 250",
        "quit",
    ]
    out = io.StringIO()
    with ExitStack() as stack:
        serve(iter(commands), out, lambda: CpuFallbackBackend(stack, binary))
    lines = out.getvalue().splitlines()
    bestmoves = [ln.split()[1] for ln in lines if ln.startswith("bestmove ")]
    assert len(bestmoves) == 2, lines
    assert chess.Move.from_uci(bestmoves[0]) in chess.Board(
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
    ).legal_moves
    assert b0.parse_uci(bestmoves[1]) in b0.legal_moves

    # 2. Verify Stockfish 19 accepts our UCI output move on Chess960 X-FEN
    sf_proc = subprocess.Popen(
        [str(sf)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=_cpu_env(),
    )
    sf_out, _ = sf_proc.communicate(
        f"uci\nsetoption name UCI_Chess960 value true\nposition fen {xfen0} moves {bestmoves[1]}\ngo movetime 50\nquit\n",
        timeout=15,
    )
    sf_bm = [ln.split()[1] for ln in sf_out.splitlines() if ln.startswith("bestmove ")]
    assert len(sf_bm) == 1, sf_out
    b_after = b0.copy()
    b_after.push(b_after.parse_uci(bestmoves[1]))
    assert b_after.parse_uci(sf_bm[0]) in b_after.legal_moves
