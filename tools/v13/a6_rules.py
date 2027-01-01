"""Independent replay of the Rust chess encoder, game status, legal actions and FEN.

Run with --binary pointing at the release build.  No model or GPU needed.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PGN = ROOT / "docs/research/quartz-alpha5-20270101/verification"
FENS = {
    "castles": "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "through_check": "r3k2r/8/8/8/8/5q2/8/R3K2R w KQkq - 0 1",
    "pinned_ep": "8/8/8/8/R2pP2k/8/8/K7 b - e3 0 1",
    "ep": "4k3/8/8/8/3pP3/8/8/K7 b - e3 0 1",
    "white_promo": "r1r1k3/1P6/8/8/8/8/8/4K3 w - - 0 1",
    "black_promo": "4k3/8/8/8/8/8/1p6/R1R1K3 b - - 0 1",
    "stalemate": "k7/2Q5/1K6/8/8/8/8/8 b - - 0 1",
    "mate_before_75": "7k/8/5KQ1/8/8/8/8/8 w - - 149 75",
    "claim_only": "4k3/8/8/8/8/8/8/R3K3 w - - 100 51",
    "bishop_dead": "4k3/8/8/8/8/b7/8/2B1K3 w - - 0 1",
    "bishop_live": "4k3/8/8/8/8/1b6/8/2B1K3 w - - 0 1",
    "knights_live": "4k3/8/8/8/8/8/6N1/4K1N1 w - - 0 1",
    "knight_mate": "k7/2N5/1KN5/8/8/8/8/8 b - - 0 1",
    "double_check": "4r2k/8/8/8/1b6/8/6N1/R3K3 w - - 0 1",
}
RAYS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
KNIGHTS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def index(m):
    """Forward encoding of a python-chess legal move. UCI960 uses rook origins."""
    a, b = m.from_square, m.to_square
    dx, dy = b % 8 - a % 8, b // 8 - a // 8
    if m.promotion in (2, 3, 4):
        plane = 64 + 3 * (dx + 1) + m.promotion - 2
    elif (dx, dy) in KNIGHTS:
        plane = 56 + KNIGHTS.index((dx, dy))
    else:
        distance = max(abs(dx), abs(dy))
        if not distance or dx % distance or dy % distance:
            raise ValueError("unencodable move")
        plane = 7 * RAYS.index((dx // distance, dy // distance)) + distance - 1
    return 73 * a + plane


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


@contextmanager
def engine(path):
    with subprocess.Popen(
        [str(path), "--state151"],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=1,
    ) as proc:

        def rpc(cmd, **kw):
            proc.stdin.write(json.dumps(dict(cmd=cmd, **kw)) + "\n")
            proc.stdin.flush()
            reply = json.loads(proc.stdout.readline())
            require(reply.get("ok") is True, reply.get("error"))
            return reply

        try:
            yield rpc
        finally:
            proc.stdin.close()
            proc.wait(timeout=5)


def planes(board, history):
    import chess

    rows = np.zeros((36, 64), dtype=np.float32)
    for square, piece in board.piece_map().items():
        rows[6 * int(piece.color != board.turn) + piece.piece_type - 1, square] = 1
    rows[12] = board.is_repetition(2)
    rows[13] = 1
    for i, occ in enumerate(reversed(history[-7:])):
        for j, c in enumerate((board.turn, not board.turn)):
            rows[14 + 2 * i + j, list(chess.scan_forward(occ[c]))] = 1
    rows[28] = int(board.turn)
    rows[29] = min(1, board.fullmove_number / 200)
    for i, c in enumerate((chess.WHITE, chess.BLACK)):
        rows[30 + 2 * i] = board.has_kingside_castling_rights(c)
        rows[31 + 2 * i] = board.has_queenside_castling_rights(c)
    rows[34] = min(1, board.halfmove_clock / 100)
    if board.ep_square is not None:
        rows[35, board.ep_square] = 1
    return rows


def verify(r, b, hist, stats):
    fen = b.fen(shredder=b.chess960, en_passant="fen")
    require(b.is_valid() and r["metadata"]["fen"] == fen, ("fen", fen, r["metadata"]))
    require(
        r["current_player"] == (1 if b.turn else -1)
        and r["state_version"] == len(hist),
        fen,
    )
    z = b.outcome(claim_draw=False)
    score = None if z is None else 0 if z.winner is None else (1 if z.winner else -1)
    require(
        r["terminal"] == (z is not None) and r["outcome_first"] == score,
        ("terminal", fen),
    )
    expected = {} if z else {m.uci(): index(m) for m in b.legal_moves}
    actual = {m["wire"]: m["policy_idx"] for m in r["legal"]}
    require(
        len(actual) == len(r["legal"]) == len(set(actual.values()))
        and expected == actual,
        ("legal", fen, expected, actual),
    )
    raw = np.asarray(r["raw_planes"], dtype=np.float32).reshape(36, 64)
    bad = np.flatnonzero((raw != planes(b, hist)).any(1))
    require(r["encoder_revision"] == 2 and not len(bad), ("planes", fen, bad.tolist()))
    stats["states"] += 1
    stats["legal_actions"] += len(expected)


def replay(rpc, b, moves, stats, options):
    hist = []
    r = rpc(
        "open",
        lane="chess960" if b.chess960 else "chess",
        initial_options=options,
        include_features=True,
    )
    sid = r["session_id"]
    try:
        verify(r, b, hist, stats)
        for m in moves:
            require(not r["terminal"] and m in b.legal_moves, "illegal replay")
            for key, flag in (
                ("castle", b.is_castling(m)),
                ("ep", b.is_en_passant(m)),
                ("underpromotion", m.promotion in (2, 3, 4)),
            ):
                stats[key] += int(flag)
            r = rpc(
                "step",
                session_id=sid,
                state_version=len(hist),
                action={"wire": m.uci(), "policy_idx": index(m)},
                include_features=True,
            )
            hist.append(tuple(b.occupied_co))
            b.push(m)
            verify(r, b, hist, stats)
        return b.outcome(claim_draw=False)
    finally:
        rpc("close", session_id=sid)


def audit(binary):
    import chess
    import chess.pgn

    require(chess.__version__ == "1.11.2", "reference dependency")
    records = {}
    with engine(binary) as rpc:
        s = Counter()
        for fen in FENS.values():
            b = chess.Board(fen)
            for move in list(b.legal_moves) if not b.is_game_over() else [None]:
                replay(rpc, b.copy(), [move] if move else [], s, dict(fen=fen))
        b = chess.Board()
        z = replay(
            rpc,
            b,
            [chess.Move.from_uci(m) for m in "g1f3 g8f6 f3g1 f6g8".split() * 4],
            s,
            {},
        )
        require(z.termination.name == "FIVEFOLD_REPETITION", "automatic draw")
        records["special"] = dict(s)
        s = Counter()
        for i in range(960):
            b = chess.Board.from_chess960_pos(i)
            replay(rpc, b, [], s, dict(chess960_index=i))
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
                    moves = [m for m in side.legal_moves if side.is_castling(m)]
                    require(len(moves) == 1, "missing castle")
                    replay(rpc, side, moves, s, dict(fen=side.shredder_fen()))
        records["960"] = dict(s)
        print(records, flush=True)
        for section, meta in json.loads((PGN / "pgn.json").read_text()).items():
            source = PGN / f"{section}.pgn"
            require(digest(source) == meta["sha"], section)
            s = Counter()
            with source.open() as f:
                while (game := chess.pgn.read_game(f)) is not None:
                    require(not game.errors and game.board() == chess.Board(), "pgn")
                    moves = list(game.mainline_moves())
                    z = replay(rpc, game.board(), moves, s, {})
                    require(
                        z is not None
                        and z.result() == game.headers["Result"]
                        and z.termination.name == game.headers["EndRule"],
                        "result",
                    )
                    s["games"] += 1
                    s["plies"] += len(moves)
                    s[z.termination.name] += 1
            require(
                s["games"] == meta["games"] and s["plies"] == meta["plies"], "counts"
            )
            records[section] = dict(s)
            print(section, s, flush=True)
    return dict(
        binary=digest(binary),
        source=digest(Path(__file__)),
        rules=digest(ROOT / "src/games/chess.rs"),
        pgn_manifest=digest(PGN / "pgn.json"),
        reference=f"chess=={chess.__version__}",
        records=records,
        encoder_revision=2,
        claim_draw=False,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--binary", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    report = audit(args.binary)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
