"""Differential audit of Chess960 blockades, draw claims and complete legal sets.

From the repository root use python -m tools.v13.a7_rules --binary PATH --out JSON.
Requires chess==1.11.2 and NumPy. No model, network access or GPU is needed.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import chess

from tools.v13.a6_rules import ROOT, digest, engine, require, verify


def walk(rpc, board, steps, stats, *, options=None, seed=None):
    """Send wire strings, verify observations against the independent rule engine."""
    if options is None:
        options = {"fen": board.fen(shredder=board.chess960, en_passant="fen")}
    row = rpc(
        "open",
        lane="chess960" if board.chess960 else "chess",
        initial_options=options,
        include_features=True,
    )
    sid = row["session_id"]
    history = []
    rng = random.Random(seed)
    try:
        for ply in range(len(steps) + 1):
            verify(row, board, history, stats)
            for label, claim in (
                ("can_claim_fifty", board.can_claim_fifty_moves),
                ("can_claim_threefold", board.can_claim_threefold_repetition),
            ):
                expected = not board.is_game_over() and claim()
                require(
                    row["metadata"][label] is expected,
                    (label, board.fen(), row["metadata"], expected),
                )
                stats[label] += int(expected)
            if ply == len(steps) or board.is_game_over():
                break
            token = steps[ply]
            if token is None:
                token = rng.choice(sorted(move.uci() for move in board.legal_moves))
            history.append(tuple(board.occupied_co))
            move = board.parse_uci(token)
            stats["castles"] += int(board.is_castling(move))
            board.push(move)
            row = rpc(
                "step",
                session_id=sid,
                state_version=ply,
                action=token,
                include_features=True,
            )
    finally:
        rpc("close", session_id=sid)


def frozen_walls(rpc):
    """Exhaust the two-king graph with python-chess, ignoring move counters.

    python-chess does not adjudicate all dead positions. Check the stronger
    invariant that every continuation preserves the pawns and avoids check.
    """
    stats = Counter()
    for offset in (0, 1):
        for rank in range(1, 6):
            board = chess.Board(None)
            board.set_piece_at(chess.A1, chess.Piece.from_symbol("K"))
            board.set_piece_at(chess.H8, chess.Piece.from_symbol("k"))
            for file in range(offset, 8, 2):
                board.set_piece_at(8 * rank + file, chess.Piece.from_symbol("P"))
                board.set_piece_at(8 * (rank + 1) + file, chess.Piece.from_symbol("p"))
            require(board.is_valid(), board.fen())
            todo = [board]
            seen = set()
            while todo:
                node = todo.pop()
                key = (node.king(chess.WHITE), node.king(chess.BLACK), node.turn)
                if key in seen:
                    continue
                seen.add(key)
                require(not node.is_check(), node.fen())
                for move in node.legal_moves:
                    require(
                        node.piece_type_at(move.from_square) == chess.KING
                        and not node.is_capture(move),
                        (node.fen(), move),
                    )
                    child = node.copy(stack=False)
                    child.push(move)
                    todo.append(child)
                    stats["edges"] += 1
            stats["vertices"] += len(seen)
            stats["walls"] += 1
            for side in (chess.WHITE, chess.BLACK):
                board.turn = side
                r = rpc("open", lane="chess", initial_options={"fen": board.fen()})
                require(
                    r["terminal"] and r["outcome_first"] == 0 and not r["legal"],
                    board.fen(),
                )
                rpc("close", session_id=r["session_id"])
                stats["adjudicated"] += 1
            # Remove a pair, opening a gate. No draw certificate may remain.
            board.remove_piece_at(rank * 8 + offset)
            board.remove_piece_at((rank + 1) * 8 + offset)
            walk(rpc, board, [], stats)
            stats["near_misses"] += 1
    return dict(stats)


def audit(binary):
    require(chess.__version__ == "1.11.2", "reference version")
    result = {}
    with engine(binary) as rpc:
        n = 0
        for opts in [
            None,
            {"fen": 42},
            {"fen": chess.STARTING_FEN, "chess960_index": 518},
            {"chess960_index": -1},
            {"chess960_index": 960},
            {"chess960_index": 1.1},
            {"chess960_index": "1"},
            {"fen": "k7/8/8/8/8/8/PPPPPPPP/2Q1KQ2 w - - 0 1"},
            {"fen": "k7/8/8/8/8/8/PPPPPPPP/2B1K1B1 w - - 0 1"},
            {"fen": "k3r3/8/8/3p4/8/8/8/4K3 w - d6 0 1"},
            {"fen": "4k3/8/8/8/8/8/8/4K2R w - - +0 1"},
        ]:
            try:
                rpc("open", lane="chess960", initial_options=opts)
            except ValueError as err:
                require("panic" not in str(err), err)
                n += 1
            else:
                raise ValueError(("invalid root admitted", opts))
        result["rejected"] = n
        result["frozen_walls"] = frozen_walls(rpc)
        stats = Counter()
        walk(rpc, chess.Board(), "g1f3 g8f6 f3g1 f6g8".split() * 4, stats)
        for half in [98, 99, 100, 149, 150]:
            walk(rpc, chess.Board(f"4k3/8/8/8/8/8/8/R3K3 w - - {half} 100"), [], stats)
        for file in ["F", "H"]:
            b = chess.Board(f"k7/8/8/8/8/8/8/4KR1R w {file} - 0 1", chess960=True)
            walk(rpc, b, ["e1f1"] if file == "F" else ["e1e2"], stats)
        require(
            stats["can_claim_fifty"] == 3 and stats["can_claim_threefold"] == 9, stats
        )
        result["claims_and_rooks"] = dict(stats)
        stats = Counter()
        for king in range(1, 7):
            for rook in range(8):
                if king == rook:
                    continue
                for blocker in range(8):
                    if blocker in (king, rook):
                        continue
                    for piece, square in [
                        ("r", blocker),
                        ("N", blocker),
                        ("r", 48 + blocker),
                    ]:
                        b = chess.Board(None, chess960=True)
                        b.set_piece_at(king, chess.Piece.from_symbol("K"))
                        b.set_piece_at(rook, chess.Piece.from_symbol("R"))
                        b.set_piece_at(square, chess.Piece.from_symbol(piece))
                        b.set_piece_at(
                            56 + (rook + 4) % 8, chess.Piece.from_symbol("k")
                        )
                        b.castling_rights = 1 << rook
                        if not b.is_valid():
                            continue
                        for board in (b.copy(), b.mirror()):
                            steps = [
                                m.uci()
                                for m in board.legal_moves
                                if board.is_castling(m)
                            ]
                            stats["castle_denied"] += int(not steps)
                            walk(rpc, board, steps, stats)
        result["blockades_960"] = dict(stats)
        for kind in ["chess", "chess960"]:
            stats = Counter()
            for seed in range(32):
                b = (
                    chess.Board()
                    if kind == "chess"
                    else chess.Board.from_chess960_pos(seed * 29)
                )
                walk(rpc, b, [None] * 96, stats, seed=seed)
            result[kind] = dict(stats)
    return {
        "binary": digest(binary),
        "reference": f"chess=={chess.__version__}",
        "source": {
            p: digest(ROOT / p)
            for p in [
                "src/games/chess.rs",
                "src/mcts/state151.rs",
                "src/mcts/state152.rs",
                "src/mcts_server.rs",
                "tools/v13/a6_rules.py",
                "tools/v13/a7_rules.py",
            ]
        },
        "records": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evidence = audit(args.binary)
    print(evidence["records"])
    args.out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
