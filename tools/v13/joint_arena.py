"""J05. Price a three-ply certificate before v1.3 MCTS against the genuine A1.

The EXIT1 comparison preserves the A1 client's board-only initialization by
replicating stones already present at the start of a v1.3 search across all
history slices. Stones placed inside search retain their recorded history.
"""

from contextlib import ExitStack, closing
from pathlib import Path
import json
import os
import subprocess
import sys
import time
from unittest.mock import patch
import numpy as np
from . import dev_replay as d, future_cost as c, future_cost_gate as gate
from .dev_replay import digest, require

ROOT = d.OUT / "joint01/arena"
PROTOCOL = "eabe62633daaa8f99dc37aa1e7452a4964f1a60c01062f7346aece9b18bab47c"
PROOF = d.OUT / "mid01/cost/proof1/future_cost_gate"
GATE = "08a5a8b3b48264764faf5d11a3ae2a244a2661878b9e10644cd9d91928aa5102"
A1 = "d7963b7859d8d84a"
LANE = "gomoku7"
MODELS = ("EXIT1", "Gen2-174", "Combo171")


def openings():
    from scripts.p2 import p2bench as p

    bank = sorted(
        [o for o in p.opening_bank() if o["split"] == "dev"], key=lambda o: o["sha"]
    )
    require(len(bank) == 106 and bank[:24] == c.openings(), "dev rank")
    return bank[24:48]


def schedule(model):
    require(model in MODELS, "reader")
    arms = (
        [("GQ", "A1"), ("Q", "A1"), ("GA1", "A1"), ("GQ", "Q")]
        if model == "EXIT1"
        else [("GQ", "Q")]
    )
    return [
        (i, x, y, black)
        for i in range(24)
        for x, y in (arms if i % 2 == 0 else arms[::-1])
        for black in (i % 2 == 0, i % 2 == 1)
    ]


def board_history(root, planes, legal):
    p = np.asarray(planes, dtype=np.float32).reshape(17, 49).copy()
    player = 1 if p[16, 0] == 1 else -1
    board = (p[0] - p[1]) * player
    require(
        np.all(p[16] == int(player == 1))
        and np.all(board[root != 0] == root[root != 0])
        and np.flatnonzero(board == 0).tolist() == list(legal),
        "board",
    )
    for i, colour in enumerate((player, -player)):
        p[i:16:2, root == colour] = 1
    return p


def validate_input(root, tensor):
    x = tensor.detach().numpy().reshape(-1, 17, 49)
    side = 2 * x[:, 16, 0] - 1
    expected = root[None, :] * side[:, None]
    require(
        np.all(
            (x[:, :16:2] - x[:, 1:16:2])[:, :, root != 0]
            == expected[:, None, root != 0]
        ),
        "root depth",
    )
    require(np.all((x[:, 0] + x[:, 1]).sum(1) % 2 == (1 - side) / 2), "player")
    return int(np.count_nonzero((x[:, 0] + x[:, 1]).sum(1) == np.count_nonzero(root)))


class ExitWorker:
    n, ch = 49, 17

    def __init__(self, net, lane, probe, batch_tiers):
        from worker170 import LANE_ID

        require(lane == LANE and not net.training, "worker")
        self.net, self.lane_id = net, LANE_ID[lane]
        self.root = None
        self.forward = []
        self.roots = 0
        net.register_forward_pre_hook(self.observe)

    def observe(self, net, args):
        # Two workers can share the same eval-only network.
        if self.root is not None:
            self.forward.append(len(args[0]))
            self.roots += validate_input(self.root, args[0])

    def run_rows(self, rows, vectorized=True):
        import torch

        t = time.monotonic_ns()
        features = np.stack(
            [board_history(self.root, r["planes"], r["legal"]) for r in rows]
        ).reshape(-1, 17, 7, 7)
        u = time.monotonic_ns()
        with torch.inference_mode():
            logits, v = self.net(torch.from_numpy(features))
            # Use the historical full softmax, then condition on the legal list.
            probs = logits.softmax(-1).numpy()
        answer = np.zeros((len(rows), 51), np.float32)
        answer[:, 0] = v.numpy().reshape(-1)
        for i, r in enumerate(rows):
            q = probs[i, r["legal"]]
            answer[i, 1 : len(q) + 1] = q / q.sum()
        require(
            np.isfinite(answer).all() and np.allclose(answer[:, 1:].sum(1), 1), "neural"
        )
        return answer, u - t, time.monotonic_ns() - u


def qmove(sess, model, side, moves, board, seed):
    srv, gs = (sess.rc_srv, sess.rc_gs) if side == "X" else (sess.ref_srv, sess.ref_gs)
    sess._reset_game(srv)
    net = gs.worker
    offset = len(gs.batch_sizes)
    if model == "EXIT1":
        net.root = board.copy()
        net.roots = 0
        net.forward = []
    else:
        net.start("native")
    req = d.request(LANE, moves, d.A, seed, True, "virtual")
    req["virtual_clock_blocks"] = 4
    z = srv.send(req, timeout_ms=5000)["response"]
    native_stop = z.get("sims_total") == 0
    if native_stop:
        require(
            z["blocks"] == z["gpu_blocks"] == 0
            and z["controller_mode"] == d.A
            and z["clock"] == "virtual"
            and z["early_stopped"]
            and z["observer_sha256"] == sess.obs_sha
            and z["evaluator_loaded"]
            and z["evaluator_sha256"] == sess.ckpt_sha
            and z["visit_probs"] == [[z["chosen_idx"], 1.0]],
            "invalid tactical stop",
        )
    else:
        d.verify(req, z, sess.ckpt_sha, sess.obs_sha)
    batches = gs.batch_sizes[offset:]
    if model == "EXIT1":
        net.root = None
        require(
            batches == net.forward and net.roots == int(not native_stop), "exit root"
        )
        slots = sum(batches)
        physical = len(batches)
    else:
        meter = net.finish(batches)
        slots = meter["slots"]
        physical = len(meter["graphs"])
        require(
            meter["real_rows"] == sum(batches) and meter["uniform_rows"] == 0, "meter"
        )
    require(len(batches) == z["gpu_blocks"] and 0 <= z["sims_total"] <= 64, "cap")
    return dict(
        best=z["chosen_idx"],
        it=z["sims_total"],
        rows=sum(batches),
        ec=sum(batches),
        nb=physical,
        slots=slots,
        native_stop=native_stop,
        batches=batches,
        next_done=z["next_is_terminal"],
        next_win=z["next_outcome_p1"],
    )


def amove(a, board, player):
    roots = []
    hook = a.client.model.register_forward_pre_hook(
        lambda net, args: roots.append(validate_input(board, args[0]))
    )
    try:
        r = a.move(board, player)
    finally:
        hook.remove()
    require(sum(roots) >= 1 and len(roots) == r["nb"] and r["it"] <= 67, "A1 input")
    return dict(
        best=r["best"],
        it=r["it"],
        rows=r["rows"],
        ec=r["ec"],
        nb=r["nb"],
        slots=r["rows"],
        stop=r["stop"],
    )


def game(sides, sess, model, proc, opening, key):
    from scripts.p2 import p2bench as p

    rank, x, y, black = key
    moves = opening["moves"].copy()
    board = np.zeros(49, np.int8)
    board[moves] = [1, -1]
    trace = []
    winner = 0
    while len(moves) < 49:
        seed = 5701000 + 100 * rank + len(moves)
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
        elif arm.endswith("A1"):
            v = amove(sides[side], board, turn)
        else:
            v = qmove(sess, model, side, moves, board, seed)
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


def run(model, dest, pilot=False):
    from . import (
        future_search as s,
        arena_adapter as adapter,
        worker_v13 as w,
        dev_equal,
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
        if model == "EXIT1":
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
        else:
            path = d.ASSETS / "models" / d.MODELS[model]
            shared = w.load_checkpoint_file(path)
            require(shared[1] == inv["models"][path.name], "weights")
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
        if model != "EXIT1":
            for gs in (sess.rc_gs, sess.ref_gs):
                gs.worker = dev_equal.Meter(gs.worker)
        info = dict(
            **d.DEV,
            pilot=pilot,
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
                for j, key in enumerate(schedule(model)):
                    if pilot and key[0] > 0:
                        break
                    result = game(sides, sess, model, proc, ops[key[0]], key)
                    print(d.encode(result), file=file, flush=True)
                    print(model, j + 1, len(result["moves"]), flush=True)
            finally:
                proc.stdin.close()
                require(proc.wait(timeout=15) == 0, "gate process")


if __name__ == "__main__":
    run(sys.argv[1], ROOT / sys.argv[2], sys.argv[3:] == ["pilot"])
