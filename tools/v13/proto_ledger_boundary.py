"""Restart independent servers and compare odd streams across virtual stop caps."""

import json
import os
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from . import proto_ledger as p
from .dev_replay import require, digest, DEV


def summarize(rows):
    require(len(rows) == 17 and {r["index"] for r in rows} == set(range(17)), "tail")
    out = {}
    for cap in (1, 2, 3, 4, 10):
        obs = [row["caps"][str(cap)] for row in rows]
        require(
            all(0 < t["sims"] <= 16 * cap and 0 < t["blocks"] <= cap for t in obs),
            "bound",
        )
        out[str(cap)] = dict(
            sims=dict(Counter(t["sims"] for t in obs)),
            tree=sum(t["work"]["tree"] for t in obs),
            rows=sum(t["work"]["sent"] for t in obs),
        )
    return out


def main(dest):
    import numpy as np
    import torch
    from scripts.p2 import p2bench as b
    from . import dev_replay as d, arena_adapter as adapter, joint_arena as j

    torch.set_num_threads(1)
    ids, info, games = p.sources("k04")
    path = Path(os.environ["XMODEL"])
    binary = Path(os.environ["B2"]) / "proto_ledger/target/release/mcts_demo"
    require(
        digest(path) == j.c.MODEL
        and digest(d.BIN) == d.BINARY
        and digest(Path(b.RUST_BINARY)) == j.c.BINARY,
        "runtime",
    )
    b.MODELS["X1"] = (str(path), j.c.MODEL)
    q = b.Side(j.c.ANCHOR, "X1")
    q.close()
    shared = (q.client.model, j.c.MODEL, int(j.c.MODEL[:16], 16))
    obs = d.ASSETS / "observers/obs_lofgo_no_gomoku_plastic_ctm.bin"
    require(digest(obs) == info["observer"], "observer")
    source = []
    for g in games:
        if g["key"][1] != "GQ4":
            continue
        moves = info["openings"][g["key"][0]]["moves"].copy()
        for row in g["moves"]:
            if (
                row["side"] == "X"
                and not row["skipped"]
                and not row["native_stop"]
                and moves not in [m for m, _ in source]
            ):
                source.append((moves.copy(), row["seed"]))
                break
            moves.append(row["best"])
        if len(source) == 17:
            break
    require(len(source) == 17, "input")
    traces = []
    for order in (1, -1):
        results = {}
        with (
            patch.object(adapter, "make_worker173", j.ExitWorker),
            closing(
                adapter.PairedArenaSession(
                    lane=j.LANE,
                    rc_bin=binary,
                    ref_bin=d.BIN,
                    ref_protocol="v13",
                    warmup_requests=0,
                    ckpt_path=path,
                    obs_path=obs,
                    shared_model=shared,
                )
            ) as session,
        ):
            for i in list(range(17))[::order]:
                moves, seed = source[i]
                board = np.zeros(49, np.int8)
                board[moves] = [(-1) ** t for t in range(len(moves))]
                caps = {}
                for cap in (1, 2, 3, 4, 10)[::order]:
                    req = d.request(j.LANE, moves, d.A, seed, True, "virtual")
                    req["virtual_clock_blocks"] = cap

                    def ask(srv, gs):
                        session._reset_game(srv)
                        offset = len(gs.batch_sizes)
                        worker = gs.worker
                        worker.root = board.copy()
                        worker.roots = 0
                        worker.forward = []
                        try:
                            res = srv.send(req, timeout_ms=5000)["response"]
                        finally:
                            worker.root = None
                        d.verify(req, res, session.ckpt_sha, session.obs_sha)
                        batches = gs.batch_sizes[offset:]
                        require(
                            worker.forward == batches
                            and worker.roots == 1
                            and len(batches) == res["gpu_blocks"],
                            "EXIT1",
                        )
                        return res, batches

                    a, expected = ask(session.ref_srv, session.ref_gs)
                    z, batches = ask(session.rc_srv, session.rc_gs)
                    fields = (
                        "chosen_idx",
                        "blocks",
                        "sims_total",
                        "gpu_blocks",
                        "visit_probs",
                        "root_value",
                        "early_stopped",
                        "late_dropped",
                        "optional_skipped",
                    )
                    require(
                        batches == expected
                        and all(a[k] == z[k] for k in fields)
                        and z["late_dropped"] == 0,
                        "shadow",
                    )
                    p.cost(z["proto_ledger"], batches, sum(batches))
                    caps[str(cap)] = dict(
                        sims=z["sims_total"],
                        blocks=z["blocks"],
                        fingerprint=d.fingerprint({k: z[k] for k in fields}),
                        work=z["proto_ledger"],
                    )
                results[i] = dict(index=i, moves=moves, seed=seed, caps=caps)
        traces.append([results[i] for i in range(17)])
    require(traces[0] == traces[1], "restart")
    trace = dest / "boundary.json"
    with trace.open("x") as f:
        print(d.encode(traces), file=f)
    report = dict(
        **DEV,
        source=digest(Path(__file__)),
        trace=digest(trace),
        input=ids,
        summary=summarize(traces[0]),
        orders=2,
        states=17,
        comparisons=170,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
