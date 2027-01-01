"""Run the packaged adapter on the same openings. Do not pool repeats."""

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from prototype.gq4 import adapter
from . import proto_arena as runner, proto_arena_audit as audit
from .proto_arena import LANE, j, amove, require, digest

ROOT = runner.ROOT.parent / "integration"
PROOF = ROOT.parent / "speed/proto_gate"


def record(history, r):
    return dict(
        a=history[-1],
        nodes=r["nodes"],
        ns=r["ns"],
        table=r["bounds"],
        lost=max(z[1] for z in r["bounds"]) == 1,
    )


class Recorder(adapter.Gate):
    def query(self, game, history):
        r = super().query(game, history)
        self.records.append(record(history, r))
        return r


def game(gate, sides, sess, model, proc, opening, key):
    from scripts.p2 import p2bench as p

    rank, x, y, black = key
    moves = opening["moves"].copy()
    board = np.zeros(49, np.int8)
    board[moves] = [1, -1, 1, -1]
    trace = []
    winner = 0
    while len(moves) < 49:
        seed = 5801000 + 100 * rank + len(moves)
        turn = 1 if len(moves) % 2 == 0 else -1
        side, arm = ("X", x) if (turn == 1) == black else ("Y", y)

        def count():
            return (
                sum(s.rows for s in sides.values()),
                len(sess.rc_gs.batch_sizes),
                len(sess.ref_gs.batch_sizes),
            )

        before = count()
        start = time.monotonic_ns()
        chosen = None
        cert = None

        if arm.startswith("G"):
            visited = []
            v = {}
            switch = []
            gate.records = []

            def search():
                switch.append(time.monotonic_ns())
                send = sess.rc_srv.send

                def observe(req, *args, **kw):
                    got = send(req, *args, **kw)
                    if req["cmd"] == "move":
                        visited.extend(got["response"]["visit_probs"])
                    return got

                with patch.object(sess.rc_srv, "send", observe):
                    v.update(j.qmove(sess, model, side, moves, board, seed))
                switch.append(time.monotonic_ns())
                return v["best"], visited

            outcome = gate.choose(LANE, moves, search, veto=arm == "GQ4")
            end = time.monotonic_ns()
            cert = dict(
                outcome.proof, elapsed=(end if outcome.skipped else switch[0]) - start
            )
            if outcome.skipped:
                chosen = outcome.action
                require(count() == before, "unexpected evaluation")
                v = dict(best=chosen, it=0, ec=0, rows=0, slots=0, nb=0)
            elif arm == "GQ4":
                v.update(
                    proposed=outcome.first,
                    best=outcome.action,
                    visits=visited,
                    probes=gate.records[1:],
                    extra_ns=end - switch[1],
                )
        else:
            v = amove(sides[side], board, turn)
        elapsed = time.monotonic_ns() - start
        a = v["best"]
        require(type(a) is int and 0 <= a < 49 and board[a] == 0, "action")
        trace.append(
            dict(
                side=side,
                arm=arm,
                seed=seed,
                cert=cert,
                skipped=chosen is not None,
                elapsed=elapsed,
                **v,
            )
        )
        moves.append(a)
        board[a] = turn
        if p.winner_after(board, a, turn):
            winner = turn
        if v.get("native_stop"):
            require(winner == turn or len(moves) == 49, "unproved native stop")
        if "next_done" in v:
            require(
                v["next_done"] == (winner != 0 or len(moves) == 49)
                and v["next_win"] == winner,
                "outcome",
            )
        if winner:
            break
    return dict(
        key=key,
        opening=opening["opening_id"],
        moves=trace,
        score=0.5 if not winner else float((winner == 1) == black),
    )


def main():
    from functools import partial

    with patch.multiple(runner, ROOT=ROOT, PROOF=PROOF):
        if sys.argv[1] == "play":
            with (
                Recorder(PROOF) as gate,
                patch.object(runner, "game", partial(game, gate)),
            ):
                runner.run()
        elif sys.argv[1] == "audit":
            r = audit.audit()
            r.update(
                adapter=digest(Path(adapter.__file__)),
                integration=digest(Path(__file__)),
                detail=digest(ROOT / "detail.txt"),
            )
            print(json.dumps(r, indent=2, allow_nan=False))
        else:
            raise ValueError("mode")


if __name__ == "__main__":
    main()
