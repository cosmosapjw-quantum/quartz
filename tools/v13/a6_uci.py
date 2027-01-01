"""Bounded standard-chess UCI adapter for the local A6 neural worker.

Use "go" for a fixed four-block cap, "go movetime 8" for the measured
8 ms Rust request. This synchronous engine never estimates clock allocation.
"""

import argparse
from contextlib import ExitStack, closing, redirect_stdout
import os
from pathlib import Path
import re
import sys
from time import monotonic_ns


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def position(words):
    import chess

    _check(
        words and words[0] == "startpos",
        "only position startpos is supported; FEN unavailable",
    )
    _check(
        len(words) == 1 or (len(words) >= 3 and words[1] == "moves"),
        "malformed position",
    )
    moves = words[2:]
    _check(len(moves) <= 1024, "history exceeds 1024 plies")
    board = chess.Board()
    for ply, token in enumerate(moves, 1):
        _check(not board.is_game_over(claim_draw=False), "move after game end")
        _check(
            re.fullmatch("[a-h][1-8][a-h][1-8][qrbn]?", token), f"bad move at ply {ply}"
        )
        move = chess.Move.from_uci(token)
        _check(
            move in list(board.legal_moves) and move.uci() == token,
            f"illegal move at ply {ply}",
        )
        board.push(move)
    return board


def credentials(path, sha):
    if path is None and sha is None:
        return None
    _check(
        path and sha and re.fullmatch("[0-9a-f]{64}", sha),
        "provide checkpoint and SHA-256 together",
    )
    return Path(path), sha


def check_result(board, reply, clock, model, observer, controller, table):
    _check(
        reply["clock"] == clock
        and clock in ("virtual", "wall")
        and reply["budget_scope"] == ("search" if clock == "virtual" else "request")
        and reply["budget_us"] == 8000
        and reply["controller_mode"] == controller
        and reply["evaluator_loaded"] is True
        and reply["evaluator_sha256"] == model
        and reply["observer_sha256"] == observer
        and "error" not in reply,
        "unverified evaluator or search protocol",
    )
    blocks, sims = reply["blocks"], reply["sims_total"]
    _check(
        type(blocks) is int
        and blocks >= 0
        and (clock != "virtual" or blocks <= 4)
        and type(sims) is int
        and sims >= 0,
        "invalid work counters",
    )
    idx, token = reply["chosen_idx"], reply["move_str"]
    _check(type(idx) is int and idx in table and table[idx] == token, "action mismatch")
    board = board.copy()
    board.push_uci(token)
    if sims:
        pi = reply["visit_probs"]
        _check(
            len(pi) == len(dict(pi))
            and all(type(i) is int and i in table and 0 <= p <= 1 for i, p in pi)
            and abs(sum(p for _, p in pi) - 1) < 1e-5,
            "invalid visit probabilities",
        )
    else:
        _check(
            len(table) == 1 or board.is_checkmate(), "no search, forced move or mate"
        )
    return token


class Native:
    def __init__(self, stack, checkpoint):
        import chess
        import torch
        from . import a6_play as play, dev_learning as learn

        _check(chess.__version__ == "1.11.2", "unexpected chess dependency")
        play.c.tr.configure()
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(0.38)
        asset = play.bases()["G1"] if checkpoint is None else checkpoint
        _check(play.digest(asset[0]) == asset[1], "checkpoint SHA mismatch")
        binary = play.binary()
        self.enc = stack.enter_context(closing(learn.PlanesEncoder(binary)))
        self.rules = stack.enter_context(play.c.LegalProbe(binary))
        services, self.observer = play.setup(stack, self.enc, {"UCI": asset})
        self.service = services["UCI"]
        self.model = asset[1]
        self.identity = (
            f"model {self.model} observer {self.observer} binary {play.digest(binary)}"
        )
        self.reset()

    def reset(self):
        answer = self.service[0].send(dict(cmd="configure_prod", clear_cache=True))
        _check(answer["response"]["configured"], "cache reset failed")

    def search(self, board, clock):
        from . import a6_play as play
        from .a6_rules import index

        moves = [m.uci() for m in board.move_stack]
        ids = [index(m) for m in board.move_stack]
        state = self.enc.read("chess", ids)
        _check(
            play.c.outcome(board, state) is None
            and state["player"] == (1 if board.turn else -1),
            "Rust and python disagree on terminal state or side",
        )
        table = self.rules.read("chess", moves)
        play.c.legal(board, table, state["legal"])
        _check(
            table == {index(m): m.uci() for m in board.legal_moves},
            "action map disagreement",
        )
        request = play.d.request(
            "chess", moves, play.d.A, 9100000 + len(ids), True, clock
        )
        if clock == "virtual":
            request["virtual_clock_blocks"] = 4
        result = play.c.arena.c.c.play.send(self.service, request)
        reply = result["response"]
        token = check_result(
            board, reply, clock, self.model, self.observer, play.d.A, table
        )
        info = (
            f"clock {clock} blocks {reply['blocks']} sims {reply['sims_total']} "
            f"rust_client_ns {result['e2e_ns']} deadline_miss {reply.get('request_deadline_miss', 'na')}"
        )
        return token, info


def serve(lines, output, factory):
    """Run the serial command loop. A rejected position invalidates the old one."""

    def send(msg):
        print(msg, file=output, flush=True)

    engine = board = None
    for line in lines:
        words = line.split()
        if not words:
            continue
        cmd, *params = words
        try:
            if cmd == "quit":
                return
            if cmd == "uci":
                send("id name QUARTZ A6 limited")
                send("id author QUARTZ")
                send("uciok")
            elif cmd == "position":
                board = None
                try:
                    board = position(params)
                except ValueError as exc:
                    send(f"info string error {exc}")
            elif cmd == "ucinewgame":
                board = None
                if engine:
                    engine.reset()
            elif cmd == "isready":
                if engine is None:
                    engine = factory()
                    send("info string " + engine.identity)
                send("readyok")
            elif cmd == "go":
                start = monotonic_ns()
                if params not in ([], ["movetime", "8"]):
                    send(
                        "info string error supported go modes are go and go movetime 8"
                    )
                    send("bestmove 0000")
                elif board is None:
                    send("info string error missing valid position startpos")
                    send("bestmove 0000")
                elif board.is_game_over(claim_draw=False):
                    send("info string terminal " + board.outcome().termination.name)
                    send("bestmove 0000")
                else:
                    if engine is None:
                        engine = factory()
                        send("info string " + engine.identity)
                    move, info = engine.search(board, "wall" if params else "virtual")
                    _check(
                        move in {m.uci() for m in board.legal_moves}, "illegal reply"
                    )
                    send(f"info string {info} adapter_ns {monotonic_ns() - start}")
                    send(f"bestmove {move}")
            elif cmd != "stop":
                send("info string error unsupported command")
        except Exception as exc:
            send(
                "info string fatal "
                + type(exc).__name__
                + " "
                + " ".join(str(exc).split())[:240]
            )
            if cmd == "go":
                send("bestmove 0000")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=os.environ.get("QUARTZ_A6_WEIGHTS"))
    parser.add_argument("--sha256", default=os.environ.get("QUARTZ_A6_SHA256"))
    args = parser.parse_args(
        sys.argv[2:] if sys.argv[1:2] == ["tools.v13.a6_uci"] else None
    )
    checkpoint = credentials(args.checkpoint, args.sha256)
    output = sys.stdout
    with redirect_stdout(sys.stderr), ExitStack() as stack:
        if os.environ.get("QUARTZ_UCI_ON_FD3") == "1":
            output = stack.enter_context(os.fdopen(3, "w"))
        serve(sys.stdin, output, lambda: Native(stack, checkpoint))


if __name__ == "__main__":
    main()
