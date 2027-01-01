"""Standard-chess UCI. One isolated stream of searches, asynchronous stop.

Clock limits cover the adapter from go dispatch until reply preparation.
Measure position parsing and pipe/GUI overhead separately on the client.
An emergency reply is legal but never credited as a neural search.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stdout
from dataclasses import dataclass
import os
import re
import sys
from threading import RLock, Timer
from time import monotonic_ns
from unittest.mock import patch

from . import a6_uci as base
from .a6_uci import _check
from .dev_cost import BUDGET_NS, RESERVE_NS, digest

# <= 16*6 pawn moves, <= 30 captures. Each zeroing move can end a span
# of at most 150 plies. One last span includes mate on ply 150.
MAX_PLIES = 150 * (16 * 6 + 30 + 1)


def position(words):
    import chess

    _check(words and words[0] == "startpos", "need standard startpos with full history")
    _check(
        len(words) == 1 or (len(words) >= 3 and words[1] == "moves"),
        "malformed history",
    )
    _check(len(words) - 2 <= MAX_PLIES, "impossible history length")
    from quartz.dead import Board

    b = Board()
    for ply, token in enumerate(words[2:], 1):
        _check(not b.is_game_over(claim_draw=False), "move after termination")
        _check(
            re.fullmatch("[a-h][1-8][a-h][1-8][qrbn]?", token), f"malformed ply {ply}"
        )
        m = chess.Move.from_uci(token)
        _check(m in list(b.legal_moves) and m.uci() == token, f"illegal ply {ply}")
        b.push(m)
    return b


class ChessProbe:
    """Extend only the A7 legal oracle. The old CLI keeps its 1024-ply contract."""

    def __init__(self, probe):
        self.probe = probe

    def read(self, game, moves):
        _check(game == "chess" and type(moves) is list, "chess history")
        if len(moves) <= 1024:
            return self.probe.read(game, moves)
        # Every ply is validated even for the extended wire path.
        b = position(["startpos", "moves", *moves])
        _check(not b.is_game_over(), "terminal position")
        r = self.probe.client.send(
            dict(cmd="move", game=game, moves=moves, diagnostic_legal_only=True)
        )["response"]
        _check(
            r.get("lane") == game and r.get("actions") and "error" not in r,
            "missing oracle",
        )
        pairs = r["actions"]
        table = {a: label for a, (_, label) in pairs}
        _check(
            len(table) == len(pairs)
            and all(type(k) is int and k >= 0 for k in table)
            and len(table) == len(set(table.values()))
            and set(table.values()) == {m.uci() for m in b.legal_moves},
            "long-history mismatch",
        )
        return table


def clock(params, white):
    """Return (hard flag time, current time share) in ns, relative to go."""
    if not params:
        return None, None
    args = {}
    _check(len(params) % 2 == 0, "missing clock value")
    for k, v in zip(params[::2], params[1::2], strict=True):
        _check(
            k in ("wtime", "btime", "winc", "binc", "movestogo", "movetime")
            and k not in args
            and re.fullmatch("[0-9]{1,10}", v)
            and int(v) < 2**31,
            "invalid clock option",
        )
        args[k] = int(v)
    if "movetime" in args:
        _check(len(args) == 1, "ambiguous clock mode")
        t = args["movetime"] * 1_000_000
        return t, t
    _check({"wtime", "btime"} <= args.keys(), "need both clocks")
    side = "w" if white else "b"
    t = args[side + "time"] * 1_000_000
    inc = args.get(side + "inc", 0) * 1_000_000
    # No guessed game length. With no known time control the fixed rust
    # request is still capped at 8 ms, and only current time can be spent.
    n = args.get("movestogo", 1)
    _check(n >= 1, "invalid movestogo")
    return t, min(t, (t + (n - 1) * inc) // n)


@dataclass
class Turn:
    start: int
    hard: int | None
    share: int | None
    board: object
    fallback: str
    timer: Timer | None = None


class Session:
    def __init__(self, output, factory, worker):
        self.output = output
        self.factory = factory
        self.worker = worker
        self.lock = RLock()
        self.board = self.active = self.engine = self.failure = self.resetting = None

    def send(self, *lines):
        with self.lock:
            print(*lines, sep="\n", file=self.output, flush=True)

    def ensure(self):
        if self.failure is not None:
            raise RuntimeError("retired engine")
        if self.engine is None:
            self.engine = self.factory()
            self.send("info string " + self.engine.identity)
        return self.engine

    def reset(self):
        try:
            if self.engine is not None:
                self.engine.reset()
        except Exception as exc:
            self.failure = exc
            raise

    def finish(self, turn, reason, move=None):
        with self.lock:
            if turn is None or turn is not self.active:
                return
            self.active = None
            if turn.timer is not None:
                turn.timer.cancel()
            elapsed = monotonic_ns() - turn.start
            late = turn.hard is not None and elapsed >= turn.hard
            if late:
                # The GUI/arbiter owns final adjudication, including dead positions.
                reason = "flag_fall " + reason
            if move is None:
                reason = "emergency " + reason
                move = turn.fallback
            self.send(
                f"info string {reason} adapter_ns {elapsed} share_ns {turn.share} remaining_ns {turn.hard}",
                f"bestmove {move}",
            )

    def search(self, turn):
        try:
            with self.lock:
                if self.active is not turn:
                    return
            engine = self.ensure()
            with self.lock:
                if self.active is not turn:
                    return
                if (
                    turn.share is not None
                    and monotonic_ns() - turn.start + BUDGET_NS + RESERVE_NS
                    >= turn.share
                ):
                    self.finish(turn, "short_clock")
                    return
            move, info = engine.search(
                turn.board, "virtual" if turn.share is None else "wall"
            )
            _check(move in {m.uci() for m in turn.board.legal_moves}, "illegal reply")
            self.finish(turn, info, move)
        except Exception as exc:
            self.failure = exc
            reason = (
                "fatal " + type(exc).__name__ + " " + " ".join(str(exc).split())[:180]
            )
            self.finish(turn, reason, "0000")

    def go(self, params):
        start = monotonic_ns()
        b = self.board
        _check(b is not None, "missing position")
        ending = b.outcome(claim_draw=False)
        if ending:
            self.send(
                "info string terminal " + ending.termination.name, "bestmove 0000"
            )
            return
        hard, share = clock(params, b.turn)
        fallback = min(m.uci() for m in b.legal_moves)
        turn = Turn(start, hard, share, b, fallback)
        with self.lock:
            self.active = turn
            if self.failure is not None:
                self.finish(turn, "fatal retired engine", "0000")
                return
            if hard == 0:
                self.finish(turn, "expired", "0000")
                return
            if share is not None:
                wait = share - (monotonic_ns() - start) - RESERVE_NS
                if wait <= BUDGET_NS:
                    self.finish(turn, "short_clock")
                    return
                turn.timer = Timer(wait / 1e9, self.finish, args=(turn, "watchdog"))
                turn.timer.daemon = True
                turn.timer.start()
            self.worker.submit(self.search, turn)

    def handle(self, cmd, params):
        if cmd in ("position", "go", "stop", "quit", "ucinewgame"):
            self.finish(self.active, cmd)
        if cmd == "uci":
            self.send("id name QUARTZ A7", "id author QUARTZ", "uciok")
        elif cmd == "position":
            self.board = None
            self.board = position(params)
        elif cmd == "go":
            self.go(params)
        elif cmd == "ucinewgame":
            self.board = None
            self.resetting = self.worker.submit(self.reset)
        elif cmd == "isready":
            if self.resetting is not None:
                self.resetting.result()
                self.resetting = None
            if self.engine is None or self.failure is not None:
                self.worker.submit(self.ensure).result()
            self.send("readyok")


def serve(lines, output, factory):
    with ThreadPoolExecutor(max_workers=1) as worker:
        s = Session(output, factory, worker)
        for line in lines:
            words = line.split()
            if not words:
                continue
            cmd, *params = words
            try:
                s.handle(cmd, params)
            except ValueError as exc:
                if cmd not in ("position", "go"):
                    raise
                s.send(f"info string error {exc}")
                if cmd == "go":
                    s.send("bestmove 0000")
            if cmd == "quit":
                break
    if s.failure is not None:
        raise RuntimeError("retired engine") from s.failure


def main():
    from . import a6_play as play, a6_field

    asset = base.credentials(
        os.getenv("QUARTZ_A7_WEIGHTS"), os.getenv("QUARTZ_A7_SHA256")
    )
    binary = base.credentials(
        os.getenv("QUARTZ_A7_BINARY"), os.getenv("QUARTZ_A7_BINARY_SHA256")
    )

    def audited_binary():
        if binary is None:
            from .a7_cycle import binary as default_binary

            return default_binary()
        _check(digest(binary[0]) == binary[1], "engine SHA mismatch")
        return binary[0]

    with (
        redirect_stdout(sys.stderr),
        ExitStack() as stack,
        patch.object(play, "binary", audited_binary),
    ):

        def factory():
            engine = base.Native(stack, asset or a6_field.latest()[1]["child"])
            engine.rules = ChessProbe(engine.rules)
            return engine

        serve(sys.stdin, sys.__stdout__, factory)


if __name__ == "__main__":
    main()
