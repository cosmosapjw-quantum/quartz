"""Replay signed mate witnesses without the native engine or model.

Use python -m tools.v13.a7_verify_witness [--self-test] FILE [FILE ...].
The claimed engine and generator hashes are recorded, not authenticated.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import chess

from quartz.dead import Board, frozen_wall


def require(cond, label):
    if not cond:
        raise ValueError(label)


def live(board, counts):
    require(not frozen_wall(board), "dead pawn wall")
    require(board.outcome(claim_draw=False) is None, "past automatic termination")
    counts["live_checks"] += 1


def mates(board, counts):
    wins = set()
    for move in list(board.legal_moves):
        board.push(move)
        counts["replies_checked"] += 1
        if board.is_checkmate():
            wins.add(move.uci())
        board.pop()
    return wins


def verify_pair(row, counts):
    loss = row["loss"]
    moves = row["moves"]
    require(
        isinstance(moves, list) and moves and moves[:-1] == loss["moves"],
        "history mismatch",
    )
    b = Board()
    for token in moves[:-1]:
        live(b, counts)
        m = chess.Move.from_uci(token)
        require(m in b.legal_moves and m.uci() == token, "illegal history")
        b.push(m)
        counts["shared_plies"] += 1
    live(b, counts)
    require(not b.can_claim_draw(), "defender can claim draw")
    defenses = loss["defenses"]
    require(
        isinstance(defenses, list)
        and all(isinstance(e, list) and len(e) == 2 for e in defenses),
        "bad defense",
    )
    table = dict(defenses)
    require(
        table
        and len(table) == len(defenses)
        and set(table) == {m.uci() for m in b.legal_moves},
        "incomplete defenses",
    )
    require(moves[-1] in table, "illegal transition")
    negative = b.epd()
    for token, reply in defenses:
        b.push_uci(token)
        live(b, counts)
        wins = mates(b, counts)
        require(reply in wins, "invalid mate certificate")
        if token == moves[-1]:
            require(row["position"] == b.epd(), "positive EPD mismatch")
            require(row["mate"] == sorted(wins), "incorrect mate set")
            counts["positive_mates"] += len(wins)
        counts["defenses"] += 1
        b.pop()
    counts["pairs"] += 1
    return negative, row["position"]


def verify(paths, self_test=False):
    seen = set()
    result = []
    for path in paths:
        raw = path.read_bytes()
        doc = json.loads(raw)
        rows = doc["pairs"]
        require(len(rows) == 64, "expected 64 signed pairs")
        counts = Counter()
        for i, row in enumerate(rows):
            try:
                for key in verify_pair(row, counts):
                    require(key not in seen, "duplicate signed EPD")
                    seen.add(key)
            except Exception as exc:
                raise ValueError(f"{path} pair {i} {exc}") from exc
        if self_test:
            bad = dict(
                rows[0],
                loss=dict(rows[0]["loss"], defenses=rows[0]["loss"]["defenses"][1:]),
            )
            try:
                verify_pair(bad, Counter())
            except ValueError as exc:
                require(
                    str(exc) == "incomplete defenses", "unexpected negative control"
                )
                counts["malformed_rejected"] += 1
            else:
                raise ValueError("malformed witness accepted")
        result.append(
            dict(
                sha256=sha256(raw).hexdigest(),
                declared_engine=doc["engine"],
                declared_source=doc["source"],
                counts=dict(counts),
            )
        )
    return dict(reference=chess.__version__, distinct_epd=len(seen), results=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.paths, args.self_test), sort_keys=True, indent=2))
