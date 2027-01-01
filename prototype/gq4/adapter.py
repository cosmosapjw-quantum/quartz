"""Standard-library adapter for one synchronous QUARTZ search stream per Gate."""

from dataclasses import dataclass
import json
import math
import os
import selectors
import time
import subprocess
import threading
from pathlib import Path

GAMES = {
    "gomoku7": 49,
    "hex5": 25,
    "gravity_connect4": 7,
    "othello6": 37,
    "othello8": 65,
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def ranking(first, legal, visits):
    check(type(first) is int and first in legal, "illegal MCTS proposal")
    v = {}
    for a, x in visits:
        check(
            type(a) is int
            and a in legal
            and a not in v
            and type(x) in (int, float)
            and 0 <= x <= 1,
            "malformed visits",
        )
        v[a] = x
    check(abs(math.fsum(v.values()) - 1) < 1e-5, "visit probabilities must sum to one")
    return [first] + sorted(
        (a for a in legal if a != first), key=lambda a: (-v.get(a, 0), a)
    )


def certified(bounds):
    return next(
        (a for a, lo, _ in bounds if all(a == b or lo >= hi for b, _, hi in bounds)),
        None,
    )


@dataclass(frozen=True)
class Result:
    action: int
    skipped: bool
    first: int
    proof: dict
    probes: list


class Gate:
    """One trusted local Rust worker. The caller supplies a lazy MCTS callback."""

    def __init__(self, exe, *, timeout=2.0):
        check(
            type(timeout) in (int, float) and 0 < timeout <= 86400,
            "timeout seconds out of range",
        )
        self.timeout = timeout
        self.exe = str(Path(exe).resolve(strict=True))
        self.lock = threading.Lock()
        self.proc = None

    def __enter__(self):
        check(self.proc is None, "already open")
        self.proc = subprocess.Popen(
            [self.exe],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="ascii",
        )
        self.poller = selectors.PollSelector()
        self.poller.register(self.proc.stdout, selectors.EVENT_READ)
        return self

    def __exit__(self, *exc):
        p = self.proc
        self.proc = None
        if p is not None:
            try:
                self.poller.close()
                p.stdin.close()
                p.wait(timeout=2)
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
                p.stdout.close()

    def query(self, game, history):
        check(game in GAMES, "unsupported game")
        moves = tuple(history)
        cap = GAMES[game]
        check(
            len(moves) <= 120 and all(type(a) is int and 0 <= a < cap for a in moves),
            "invalid history",
        )
        with self.lock:
            p = self.proc
            if p is None or p.poll() is not None:
                raise RuntimeError("gate not running")
            print(game, *moves, file=p.stdin, flush=True)
            limit = time.monotonic() + self.timeout
            data = bytearray()
            while len(data) < 4096 and not data.endswith(b"\n"):
                left = limit - time.monotonic()
                if left <= 0 or not self.poller.select(left):
                    p.kill()
                    p.wait()
                    raise TimeoutError("gate response timeout")
                chunk = os.read(p.stdout.fileno(), 4096 - len(data))
                if not chunk:
                    break
                data.extend(chunk)
            raw = data.decode("ascii")
            if raw.count("\n") != 1 or not raw.endswith("\n"):
                p.kill()
                p.wait()
                raise RuntimeError("framing error")
        msg = json.loads(raw)
        if isinstance(msg, dict):
            raise ValueError(msg.get("error", "unexpected response"))
        player, n, ns, bounds = msg
        check(
            type(player) is int
            and player == (-1) ** len(moves)
            and type(n) is int
            and n > 0
            and type(ns) is int
            and ns >= 0
            and isinstance(bounds, list)
            and bounds,
            "malformed report",
        )
        last = -1
        for a, lo, h in bounds:
            check(
                all(type(x) is int for x in (a, lo, h))
                and last < a < cap
                and -1 <= lo <= h <= 1,
                "malformed bounds",
            )
            last = a
        return dict(nodes=n, ns=ns, bounds=bounds)

    def choose(self, game, history, search, *, veto=True):
        moves = tuple(history)
        proof = self.query(game, moves)
        z = proof["bounds"]
        selected = certified(z)
        if selected is not None:
            return Result(selected, True, selected, proof, [])
        first, visits = search()
        order = ranking(first, [a for a, _, _ in z], visits)
        probes = []
        if veto:
            intervals = {a: (lo, h) for a, lo, h in z}
            for a in order:
                lo, h = intervals[a]
                if h == -1:
                    continue
                if lo >= 0:
                    return Result(a, False, first, proof, probes)
                r = self.query(game, (*moves, a))
                probes.append([a, r["nodes"], r["bounds"]])
                if not any(lo == 1 for _, lo, _ in r["bounds"]):
                    return Result(a, False, first, proof, probes)
        return Result(first, False, first, proof, probes)
