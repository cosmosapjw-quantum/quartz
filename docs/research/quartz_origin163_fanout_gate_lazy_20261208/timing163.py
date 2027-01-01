#!/usr/bin/env python3
"""Origin163 C05: paired complete-query CPU timing across six arms (Origin161/162 protocol).

Arms (rotated per root, budget, repeat):
  b161_V2       mcts_demo161 with QUARTZ161_V2=1 (published V2)
  b163_V2       mcts_demo163 with QUARTZ161_V2=1 (control)
  b163_lazy162  mcts_demo163 with QUARTZ161_V2=1, QUARTZ162_LAZY_TT=1 (Origin162 lazy)
  b163_lazypref mcts_demo163 with QUARTZ161_V2=1, QUARTZ162_LAZY_TT=1, QUARTZ163_LAZY_PREFETCH=1
  b163_reuse    mcts_demo163 with QUARTZ161_V2=1, QUARTZ163_TT_REUSE=1
  b163_V4       mcts_demo163 with QUARTZ163_V4=1 (V2 + reuse + hybrid)
"""

import argparse
import concurrent.futures
import gzip
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

import engine163 as E

OUT = E.RUN / "timing163"
BUDGETS = (32, 128)
REPEATS = 3
ROOTS = 64
FIELDS = ("process", "stop", "init", "iters", "faults", "buckets", "reused", "chosen")


def arms():
    b163 = E.read(E.RUN / "native163" / "BUILD163.json")["sha256"]
    return [
        ("b161_V2", E.BINARY161, E.BINARY161_SHA, {"QUARTZ161_V2": "1"}),
        ("b163_V2", E.BINARY163, b163, {"QUARTZ161_V2": "1"}),
        (
            "b163_lazy162",
            E.BINARY163,
            b163,
            {"QUARTZ161_V2": "1", "QUARTZ162_LAZY_TT": "1"},
        ),
        (
            "b163_lazypref",
            E.BINARY163,
            b163,
            {
                "QUARTZ161_V2": "1",
                "QUARTZ162_LAZY_TT": "1",
                "QUARTZ163_LAZY_PREFETCH": "1",
            },
        ),
        (
            "b163_reuse",
            E.BINARY163,
            b163,
            {"QUARTZ161_V2": "1", "QUARTZ163_TT_REUSE": "1"},
        ),
        ("b163_V4", E.BINARY163, b163, {"QUARTZ163_V4": "1"}),
    ]


def test_roots(lane, count):
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
        return json.load(f)[:count]


def query(native, model, n, sd):
    before = E.minor_faults(native.p.pid)
    r = native.fixed(model, n, sd)
    after = E.minor_faults(native.p.pid)
    o162 = r["memory"].get("origin162") or {}
    o163 = r["memory"].get("origin163") or {}
    return (
        r["process_cpu_ns"],
        r["cpu_used_at_stop_ns"],
        r["initialization_cpu_ns"],
        r["iterations"],
        after - before,
        o162.get("tt_materialized_buckets", 256),
        o163.get("tt_reused_buckets", 0),
        r["chosen"]["move_id"],
    )


def timing_lane(lane):
    final = OUT / f"{lane}.npz"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    frozen = str(E.frozen_model(lane))
    roots = test_roots(lane, ROOTS)
    spec = arms()
    names = [a[0] for a in spec]
    data = {
        (f, n): np.zeros((ROOTS, len(BUDGETS), REPEATS), dtype=np.int64)
        for f in FIELDS
        for n in names
    }
    natives, lives, load = {}, {}, []
    try:
        for name, binary, digest, env in spec:
            E.bind_binary(binary, digest, kernel="transposed", extra_env=env)
            natives[name] = E.Native(OUT / "logs" / f"{lane}-{name}.jsonl")
            natives[name].open(lane, roots[0]["history"], features=False)
            natives[name].fixed(frozen, 8, E.seed("timing163-warm", lane, name))
            natives[name].forget()
        for i, root in enumerate(roots):
            for name in names:
                natives[name].open(lane, root["history"], features=False)
            load.append(os.getloadavg()[0])
            for j, n in enumerate(BUDGETS):
                for rep in range(REPEATS):
                    shift = (i + j + rep) % len(names)
                    for name in names[shift:] + names[:shift]:
                        out = query(
                            natives[name],
                            frozen,
                            n,
                            E.seed("timing163", lane, root["id"], n, rep),
                        )
                        for f, v in zip(FIELDS, out):
                            data[(f, name)][i, j, rep] = v
            for name in names:
                natives[name].forget()
    finally:
        for name, nat in natives.items():
            lives[name] = nat.close()
    arrays = {f"{f}__{n}": v for (f, n), v in data.items()}
    arrays["load"] = np.asarray(load)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name("pending_" + final.name)
    np.savez_compressed(tmp, **arrays)
    tmp.rename(final)
    E.write(
        OUT / f"{lane}.json",
        dict(
            schema="origin163_timing_panel/v1",
            lane=lane,
            roots=[r["id"] for r in roots],
            games=[r["game"] for r in roots],
            arms=names,
            lives=lives,
            npz_sha256=E.sha(final),
            native_cpu_ns=sum(v["cpu_ns"] for v in lives.values()),
            producer_sha256=E.sha(__file__),
        ),
    )
    print("TIMING163", lane, round(float(np.mean(load)), 1), flush=True)
    return dict(lane=lane)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lane", action="append")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    order = sorted(
        args.lane or E.lanes(),
        key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1),
    )
    load0 = os.getloadavg()

    def run():
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=ctx
        ) as pool:
            return list(pool.map(timing_lane, order))

    value, cost = E.invocation_cost(run)
    E.write(
        E.RUN / "cost163" / f"timing-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin163_command_cost/v1",
            command="timing",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
            load_at_start=load0,
            load_at_end=os.getloadavg(),
        ),
    )
    print("COMMAND163 timing", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
