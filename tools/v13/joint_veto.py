"""Prospective development contrast for a depth-four loss veto."""

import os
import json
from pathlib import Path
import subprocess
import time
from contextlib import ExitStack, closing
from unittest.mock import patch
import numpy as np
from . import joint_arena as j
from .dev_replay import digest, require
from .joint_arena import d, c, gate, PROOF, GATE, A1, LANE, ExitWorker, amove

ROOT = d.OUT / "joint01/veto"
PROTOCOL = "4f269bc713c880b3d061fe00da771f082b378313a2c1c2c7cdda240c90f9accb"


def openings():
    from scripts.p2 import p2bench as p

    bank = sorted(
        [o for o in p.opening_bank() if o["split"] == "dev"], key=lambda o: o["sha"]
    )
    require(len(bank) == 106 and bank[24:48] == j.openings(), "bank")
    return bank[48:72]


def schedule():
    arms = ("GQ4", "GQ")
    return [
        (i, x, "A1", black)
        for i in range(24)
        for x in (arms if i % 2 == 0 else arms[::-1])
        for black in (i % 2 == 0, i % 2 == 1)
    ]


def order(legal, chosen, visits):
    v = dict(visits)
    require(
        chosen in legal
        and len(set(legal)) == len(legal)
        and len(v) == len(visits)
        and set(v) <= set(legal)
        and all(0 <= p <= 1 for p in v.values())
        and abs(sum(v.values()) - 1) < 1e-5,
        "visits",
    )
    return [chosen] + sorted(
        (a for a in legal if a != chosen), key=lambda a: (-v.get(a, 0), a)
    )


def pick(actions, refuted):
    return next((a for a in actions if not refuted(a)), actions[0])


def reconsider(sess, proc, moves, board, turn, seed):
    visits = []
    send = sess.rc_srv.send

    def intercept(req, *args, **kwargs):
        res = send(req, *args, **kwargs)
        if req["cmd"] == "move":
            visits.extend(res["response"]["visit_probs"])
        return res

    with patch.object(sess.rc_srv, "send", intercept):
        r = j.qmove(sess, "EXIT1", "X", moves, board, seed)
    start = time.monotonic_ns()
    legal = np.flatnonzero(board == 0).tolist()
    probes = []

    def refuted(a):
        print(LANE, *moves, a, file=proc.stdin, flush=True)
        player, nodes, ns, table = json.loads(proc.stdout.readline())
        require(
            player == -turn
            and [q for q, _, _ in table] == [q for q in legal if q != a],
            "reply",
        )
        lost = any(lo == 1 for b, lo, h in table)
        probes.append(dict(a=a, nodes=nodes, ns=ns, lost=lost, table=table))
        return lost

    require(not r["native_stop"] and not r["next_done"] and len(legal) > 1, "solved")
    best = pick(order(legal, r["best"], visits), refuted)
    r.update(
        proposed=r["best"],
        best=best,
        visits=visits,
        probes=probes,
        extra_ns=time.monotonic_ns() - start,
    )
    return r


def game(sides, sess, model, proc, opening, key):
    from scripts.p2 import p2bench as p

    rank, x, y, black = key
    moves = opening["moves"].copy()
    board = np.zeros(49, np.int8)
    board[moves] = [1, -1]
    trace = []
    winner = 0
    while len(moves) < 49:
        seed = 5701000 + 100 * (rank + 24) + len(moves)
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
    model = "EXIT1"
    dest = ROOT / "measured"
    from . import (
        future_search as s,
        arena_adapter as adapter,
    )
    from scripts.p2 import p2bench as p
    import torch

    require(s.HOST and s.device() == "cpu-fp32", "host")
    require(
        digest(PROOF) == GATE
        and digest(ROOT / "protocol.txt") == PROTOCOL
        and digest(d.BIN) == d.BINARY,
        "anchor",
    )
    require(
        all(
            os.environ[k] == "1"
            for k in ("QUARTZ_NO_COMPILE", "QUARTZ_DISABLE_NN_CACHE")
        ),
        "isolation",
    )
    inv = d.load_assets()
    dest.mkdir()
    ops = openings()
    with ExitStack() as stack:
        sides = {}
        path = Path(os.environ["XMODEL"])
        require(
            digest(path) == c.MODEL and digest(Path(p.RUST_BINARY)) == c.BINARY,
            "model",
        )
        p.MODELS["X1"] = (str(path), c.MODEL)
        sides = {
            k: c.record(stack.enter_context(closing(p.Side(c.ANCHOR, "X1"))))
            for k in ("X", "Y")
        }
        require(all(z.manifest_hash == A1 for z in sides.values()), "configuration")
        q = p.Side(c.ANCHOR, "X1")
        q.close()
        shared = (q.client.model, c.MODEL, int(c.MODEL[:16], 16))
        stack.enter_context(patch.object(adapter, "make_worker173", ExitWorker))
        obs = d.ASSETS / "observers/obs_lofgo_no_gomoku_plastic_ctm.bin"
        require(digest(obs) == inv["observers"][obs.name], "observer")
        sess = stack.enter_context(
            closing(
                adapter.PairedArenaSession(
                    lane=LANE,
                    rc_bin=d.BIN,
                    ref_bin=d.BIN,
                    ref_protocol="v13",
                    warmup_requests=0,
                    ckpt_path=path,
                    obs_path=obs,
                    shared_model=shared,
                )
            )
        )
        info = dict(
            **d.DEV,
            pilot=False,
            backend=digest(Path(j.__file__)),
            source=digest(Path(__file__)),
            protocol=PROTOCOL,
            model=model,
            weights=digest(path),
            gate=GATE,
            binary=d.BINARY,
            anchor=A1 if sides else None,
            anchor_binary=c.BINARY if sides else None,
            runner=digest(Path(p.__file__)),
            observer=sess.obs_sha,
            device="cpu-fp32",
            torch=torch.__version__,
            openings=ops,
        )
        (dest / "id.json").write_text(d.encode(info) + "\n")
        with (
            subprocess.Popen(
                [str(PROOF)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
            ) as proc,
            (dest / "games.jsonl").open("x") as file,
        ):
            try:
                for seq, key in enumerate(schedule()):
                    result = game(sides, sess, model, proc, ops[key[0]], key)
                    print(d.encode(result), file=file, flush=True)
                    print(model, seq + 1, len(result["moves"]), flush=True)
            finally:
                proc.stdin.close()
                require(proc.wait(timeout=15) == 0, "gate process")


if __name__ == "__main__":
    run()
