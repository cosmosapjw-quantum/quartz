"""Paired development transport to fresh four-ply starts with real A1 and GQ4."""

import json
import random
import time
from contextlib import redirect_stdout
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import joint_veto as parent
from .joint_veto import j, gate, LANE, reconsider, amove
from .dev_replay import OUT, DEV, digest, require, fingerprint

N = 48
ROOT = OUT / "proto01/k04"
PROOF = ROOT.parent / "engine/proto_gate"
PROTOCOL = "43c6dbc2f34dd9afdb93d68091a645dfe6cef125eafaabbef1dac500b9c32b3c"


def schedule():
    return [
        (i, x, "A1", b)
        for i in range(N)
        for x in (("GQ4", "GQ") if i % 2 == 0 else ("GQ", "GQ4"))
        for b in (i % 2 == 0, i % 2 == 1)
    ]


def canonical(moves):
    require(
        len(moves) == len(set(moves)) == 4
        and all(type(m) is int and 0 <= m < 49 for m in moves),
        "four legal placements",
    )
    a = np.zeros((7, 7), dtype=np.int8)
    a.ravel()[moves] = [1, -1, 1, -1]
    return min(np.rot90(x, i).tobytes().hex() for x in (a, a[::-1]) for i in range(4))


def design():
    from scripts.p2 import p2bench as p
    from . import fusion_reader as f

    bank = {
        o["opening_id"]: o["moves"] for o in p.opening_bank() if o["split"] == "dev"
    }
    require(len(bank) == 106, "original dev")
    paths = (
        ["mid01/cost/run1"]
        + ["joint01/arena/" + k for k in j.MODELS]
        + ["joint01/veto/measured", "joint01/replica/measured"]
    )
    prior = set()
    source = {}
    for k in paths:
        path = OUT / k / "games.jsonl"
        source[k] = digest(path)
        for game0 in map(json.loads, path.read_text().splitlines()):
            prior.add(
                canonical(
                    bank[game0["opening"]] + [r["best"] for r in game0["moves"][:2]]
                )
            )
    with redirect_stdout(sys.stderr):
        train, ev, *_ = f.panel()
    rows = train[LANE] + ev[LANE]
    require((len(train[LANE]), len(ev[LANE])) == (48, 76), "Reader panel")
    # Block any ambiguous color assignment to an occupied subset in train or eval.
    from itertools import combinations

    occupied = set()
    for r in rows:
        if len(r["legal"]) == 45:
            stones = set(range(49)) - set(r["legal"])
            for mine in combinations(sorted(stones), 2):
                m, n = sorted(stones - set(mine))
                occupied.add(canonical([mine[0], m, mine[1], n]))
    blocked = prior | occupied
    rng = random.Random(580001)
    ops = []
    rejects = 0
    for op in rng.sample(sorted(bank), N):
        prefix = bank[op]
        rest = sorted(set(range(49)) - set(prefix))
        for _ in range(100):
            mv = prefix + rng.sample(rest, 2)
            key = canonical(mv)
            if key not in blocked:
                blocked.add(key)
                break
            rejects += 1
        else:
            raise ValueError("opening generation")
        ops.append(
            dict(
                opening_id="K4_" + "_".join(map(str, mv)),
                parent=op,
                moves=mv,
                orbit=key,
            )
        )
    return dict(
        **DEV,
        protocol=PROTOCOL,
        parents=source,
        old_orbits=len(prior),
        blocked_training_forms=len(occupied),
        train_eval=fingerprint(rows),
        rejections=rejects,
        openings=ops,
    )


def openings():
    return json.loads((ROOT / "plan.json").read_text())["openings"]


def game(sides, sess, model, proc, opening, key):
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
            print(LANE, *moves, file=proc.stdin, flush=True)
            player, nodes, ns, bounds = json.loads(proc.stdout.readline())
            require(
                player == turn
                and [k for k, _, _ in bounds] == np.flatnonzero(board == 0).tolist(),
                "proof",
            )
            chosen = gate.choose(bounds)
            cert = dict(
                nodes=nodes, ns=ns, bounds=bounds, elapsed=time.monotonic_ns() - start
            )
        if chosen is not None:
            require(count() == before, "unexpected evaluation")
            v = dict(best=chosen, it=0, ec=0, rows=0, slots=0, nb=0)
        elif arm == "GQ4":
            v = reconsider(sess, proc, moves, board, turn, seed)
        elif arm.endswith("A1"):
            v = amove(sides[side], board, turn)
        else:
            v = j.qmove(sess, model, side, moves, board, seed)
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


def run():
    require(digest(ROOT / "protocol.txt") == PROTOCOL, "protocol")
    meta = dict(
        source=digest(Path(__file__)),
        gate=digest(PROOF),
        plan=digest(ROOT / "plan.json"),
    )
    with (ROOT / "frozen.json").open("x") as out:
        json.dump(meta, out)
    with patch.multiple(
        parent,
        ROOT=ROOT,
        PROOF=PROOF,
        GATE=meta["gate"],
        PROTOCOL=PROTOCOL,
        openings=openings,
        schedule=schedule,
        game=game,
    ):
        parent.run()


if __name__ == "__main__":
    if sys.argv[1:] == ["plan"]:
        panel = design()
        with (ROOT / "plan.json").open("x") as stream:
            json.dump(panel, stream, indent=2)
    elif sys.argv[1:] == ["play"]:
        run()
    else:
        raise SystemExit("choose plan or play")
