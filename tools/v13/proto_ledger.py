"""Instrumented, isolated EXIT1 replay of development games on the sealed RC.

Replay only. The Rust counters are thread local and require serial virtual search.
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path
from contextlib import ExitStack, closing
from unittest.mock import patch

from .dev_replay import DEV, require, digest

RC = "cfc44f482d289cf658dd95fa85b8377ccb7c77d9"
COUNTERS = (
    "tree",
    "wrapped",
    "terminal",
    "fallback",
    "hit",
    "prior_hit",
    "requested",
    "cache_saved",
    "sent",
    "calls",
    "consumed",
)


def cost(row, batches, slots):
    """Reconcile Rust logical counts, IPC batch log, and exact EXIT1 tensor lengths."""
    require(
        set(row) == set(COUNTERS) | {"batches"}
        and all(type(row[k]) is int and row[k] >= 0 for k in COUNTERS),
        "invalid counter",
    )
    require(
        type(slots) is int
        and type(batches) is list
        and type(row["batches"]) is list
        and all(type(x) is int and x > 0 for x in batches + row["batches"])
        and row["batches"] == batches,
        "batches",
    )
    require(
        row["calls"] == len(batches) and row["sent"] == sum(batches) == slots,
        "paid inputs",
    )
    require(row["sent"] + row["cache_saved"] == row["requested"], "prefetch")
    require(
        row["tree"] == row["hit"] + row["terminal"] + row["fallback"]
        and row["wrapped"] <= row["tree"],
        "tree",
    )
    require(
        row["prior_hit"] == 0
        and row["consumed"] <= min(row["sent"], row["hit"])
        and bool(row["consumed"]) == bool(row["hit"]),
        "cache",
    )
    return Counter(
        {k: row[k] for k in COUNTERS},
        unused=row["sent"] - row["consumed"],
        reuse=row["hit"] - row["consumed"],
    )


def sources(name):
    from . import dev_replay as d

    assert name in ("veto", "replica", "k04")
    folder = d.OUT / ("proto01" if name == "k04" else "joint01") / name / "measured"
    info, raw = folder / "id.json", folder / "games.jsonl"
    ids = dict(id=digest(info), raw=digest(raw))
    if name != "k04":
        z = json.loads(
            Path(
                "docs/research/quartz-joint-20270101", name.upper() + ".json"
            ).read_text()
        )
        require(all(ids[k] == z[k] for k in ids), "frozen data")
    return (
        ids,
        json.loads(info.read_text()),
        [json.loads(z) for z in raw.read_text().splitlines()],
    )


def evaluate(sess, side, moves, board, seed):
    from . import joint_arena as j

    srv = sess.rc_srv if side == "X" else sess.ref_srv
    send = srv.send
    responses = []

    def observe(req, *args, **kwargs):
        resp = send(req, *args, **kwargs)
        if req["cmd"] == "move":
            responses.append(resp["response"])
        return resp

    with patch.object(srv, "send", observe):
        result = j.qmove(sess, "EXIT1", side, moves, board, seed)
    (response,) = responses
    return result, response


def replay(sess, name, out):
    from . import joint_arena as j
    from . import dev_replay as d
    import numpy as np

    ids, info, games = sources(name)
    require(
        info["anchor"] == j.A1
        and info["weights"] == j.c.MODEL
        and info["binary"] == d.BINARY
        and info["anchor_binary"] == j.c.BINARY
        and info["observer"] == sess.obs_sha,
        "assets",
    )
    n = len(info["openings"])
    expected = {
        (i, x, "A1", black)
        for i in range(n)
        for x in ("GQ", "GQ4")
        for black in (True, False)
    }
    require(
        len(games) == len(expected) and {tuple(g["key"]) for g in games} == expected,
        "pairs",
    )
    trace = out / (name + ".jsonl")
    read = 0
    with trace.open("x") as fp:
        for game in games:
            op = info["openings"][game["key"][0]]
            require(op["opening_id"] == game["opening"], "opening")
            moves = op["moves"].copy()
            board = np.zeros(49, np.int8)
            board[moves] = [1, -1] * (len(moves) // 2)
            for row in game["moves"]:
                require(row["best"] in range(49) and board[row["best"]] == 0, "history")
                record = dict(
                    key=game["key"],
                    ply=len(moves),
                    seed=row["seed"],
                    side=row["side"],
                    best=row["best"],
                )
                if row["side"] == "Y":
                    require(
                        row["arm"] == "A1"
                        and row["ec"] == row["rows"] == row["slots"]
                        and row["nb"] <= row["rows"],
                        "A1",
                    )
                    record.update(ec=row["ec"], batches=row["nb"])
                elif row["skipped"]:
                    require(
                        row["it"]
                        == row["ec"]
                        == row["rows"]
                        == row["slots"]
                        == row["nb"]
                        == 0,
                        "skip",
                    )
                    record["skip"] = True
                else:
                    read += 1
                    original, x = evaluate(sess, "Y", moves, board, row["seed"])
                    measured, y = evaluate(sess, "X", moves, board, row["seed"])
                    for k in (
                        "visit_probs",
                        "root_value",
                        "blocks",
                        "gpu_blocks",
                        "late_dropped",
                        "optional_skipped",
                    ):
                        require(x[k] == y[k], f"RC comparison {k}")
                    require(
                        original == measured and x["late_dropped"] == 0,
                        "matched replay",
                    )
                    for k in (
                        "it",
                        "ec",
                        "nb",
                        "batches",
                        "slots",
                        "rows",
                        "native_stop",
                    ):
                        require(measured[k] == row[k], f"raw field {k}")
                    require(
                        measured["best"] == row.get("proposed", row["best"])
                        and row.get("visits", x["visit_probs"]) == x["visit_probs"],
                        "raw policy",
                    )
                    work = y["proto_ledger"]
                    cost(work, measured["batches"], measured["slots"])
                    record.update(
                        original=original,
                        visits=x["visit_probs"],
                        work=work,
                        score=x["root_value"],
                    )
                print(d.encode(record), file=fp)
                board[row["best"]] = (-1) ** len(moves)
                moves.append(row["best"])
    return dict(**ids, moves=read, games=len(games), trace=digest(trace))


def run(name, dest):
    from . import joint_arena as j, dev_replay as d, arena_adapter as adapter
    from scripts.p2 import p2bench as p
    import torch

    torch.set_num_threads(1)
    path = Path(os.environ["XMODEL"])
    binary = Path(os.environ["B2"]) / "proto_ledger/target/release/mcts_demo"
    require(
        digest(path) == j.c.MODEL
        and digest(d.BIN) == d.BINARY
        and digest(Path(p.RUST_BINARY)) == j.c.BINARY,
        "runtime",
    )
    require(
        os.environ["QUARTZ_DISABLE_NN_CACHE"] == "1"
        and os.environ["QUARTZ_NO_COMPILE"] == "1",
        "isolation",
    )
    p.MODELS["X1"] = (str(path), j.c.MODEL)
    q = p.Side(j.c.ANCHOR, "X1")
    q.close()
    shared = (q.client.model, j.c.MODEL, int(j.c.MODEL[:16], 16))
    obs = d.ASSETS / "observers/obs_lofgo_no_gomoku_plastic_ctm.bin"
    with ExitStack() as stack:
        stack.enter_context(patch.object(adapter, "make_worker173", j.ExitWorker))
        sess = stack.enter_context(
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
            )
        )
        meta = dict(
            **DEV,
            source=digest(Path(__file__)),
            patch=digest(Path(__file__).with_suffix(".patch")),
            rc=RC,
            rc_binary=d.BINARY,
            instrumented=digest(binary),
            weights=j.c.MODEL,
            obs=sess.obs_sha,
            torch=torch.__version__,
            evidence=replay(sess, name, dest),
        )
    (dest / (name + ".json")).write_text(d.encode(meta) + "\n")
    print(name, meta["evidence"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
