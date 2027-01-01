#!/usr/bin/env python3
"""Origin162 C05: per-query CPU of lazy transposition-table buckets and of the V3 bundle against V2
(Origin161 C05 protocol).

Per lane, the frozen hidden-32 model; four arms, each one native process for the whole lane (first search discarded):
b161_V2 = mcts_demo161 with QUARTZ161_V2=1 (published V2); b162_V2 = the C02 executable with the same switch
(control: new executable, same behaviour); b162_lazy = + QUARTZ162_LAZY_TT=1; b162_V3 = QUARTZ162_V3=1 (lazy buckets
and the hybrid rule). Test roots 0-63, logical budgets {32, 128}, three repeats; per (root, budget, repeat) the arms
run the same seed in rotated order. Per query: complete process CPU of the query (process_cpu_ns, including the
post-stop scan, retirement and drop), CPU at stop (entry + search), entry CPU (initialization_cpu_ns), iterations,
minor page faults, materialized buckets (origin162 receipt), chosen move.
Estimators (analysis in check_C05.py): min over repeats; paired per-root log-ratios; game-cluster bootstrap; lanes
within family; six families equal.
"""

import argparse
import gzip
import json
import os
import sys
import time

import numpy as np

import engine162 as E

OUT = E.RUN / "timing162"
BUDGETS = (32, 128)
REPEATS = 3
ROOTS = 64


def arms():
    b162 = E.read(E.RUN / "native162" / "BUILD162.json")["sha256"]
    return [
        ("b161_V2", E.BINARY161, E.BINARY161_SHA, {"QUARTZ161_V2": "1"}),
        ("b162_V2", E.BINARY162, b162, {"QUARTZ161_V2": "1"}),
        (
            "b162_lazy",
            E.BINARY162,
            b162,
            {"QUARTZ161_V2": "1", "QUARTZ162_LAZY_TT": "1"},
        ),
        ("b162_V3", E.BINARY162, b162, {"QUARTZ162_V3": "1"}),
    ]


def test_roots(lane, count):
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
        return json.load(f)[:count]


def query(native, model, n, sd):
    before = E.minor_faults(native.p.pid)
    r = native.fixed(model, n, sd)
    after = E.minor_faults(native.p.pid)
    o162 = r["memory"].get("origin162") or {}
    return (
        r["process_cpu_ns"],
        r["cpu_used_at_stop_ns"],
        r["initialization_cpu_ns"],
        r["iterations"],
        after - before,
        o162.get("tt_materialized_buckets", -1),
        r["chosen"]["move_id"],
    )


FIELDS = ("process", "stop", "init", "iters", "faults", "buckets", "chosen")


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
            natives[name].fixed(frozen, 8, E.seed("timing162-warm", lane, name))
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
                            E.seed("timing162", lane, root["id"], n, rep),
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
    temporary = final.with_name("pending_" + final.name)
    np.savez_compressed(temporary, **arrays)
    temporary.rename(final)
    E.write(
        OUT / f"{lane}.json",
        dict(
            schema="origin162_timing_panel/v1",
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
    print("TIMING162", lane, round(float(np.mean(load)), 1), flush=True)
    return dict(lane=lane)


def main():
    import concurrent.futures
    import multiprocessing

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--lane", action="append")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    order = sorted(
        args.lane or E.lanes(),
        key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1),
    )
    load0 = os.getloadavg()

    def run():
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=context
        ) as pool:
            return list(pool.map(timing_lane, order))

    value, cost = E.invocation_cost(run)
    E.write(
        E.RUN / "cost162" / f"timing-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin162_command_cost/v1",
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
    print("COMMAND162 timing", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
