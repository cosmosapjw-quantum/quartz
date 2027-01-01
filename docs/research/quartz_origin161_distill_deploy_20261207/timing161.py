#!/usr/bin/env python3
"""Origin161 C05: complete per-query CPU of the V2 bundle against package V, and kappa of widths 64/128.

Bundle panel. Per lane, the frozen hidden-32 model; three arms, each one native process for the whole lane
(first search discarded as warm-up): b160_V = mcts_demo160 with QUARTZ160_V=1 (Origin160 package V),
b161_V = mcts_demo161 with QUARTZ160_V=1 (control: same switches, new executable), b161_V2 = mcts_demo161
with QUARTZ161_V2=1. Test roots 0-63, logical budgets {32, 128}, three repeats; per (root, budget, repeat)
the arms run the same seed in rotated order. Per query: whole query CPU, initialization CPU (entry
segment), iterations, clock reads and the minor page faults of the native process during the query.
Width panel. Per lane, b161_V2 with the C04 label-arm students of widths 32, 64 and 128 (seed 1595101),
same roots, budgets and rotation; kappa_h = paired ratio of query CPU of width h to width 32 at equal N.
Estimators (analysis161 timing): min over repeats; paired per-root log-ratios; game-cluster bootstrap;
lanes within family; six families equal.
"""

import argparse
import gzip
import json
import os
import sys
import time

import numpy as np

import engine161 as E

OUT = E.RUN / "timing161"
BUDGETS = (32, 128)
REPEATS = 3
ROOTS = 64
BUNDLE_ARMS = [
    ("b160_V", E.BINARY160, E.BINARY160_SHA, {"QUARTZ160_V": "1"}),
    ("b161_V", E.BINARY161, None, {"QUARTZ160_V": "1"}),
    ("b161_V2", E.BINARY161, None, {"QUARTZ161_V2": "1"}),
]
WIDTHS = (32, 64, 128)


def test_roots(lane, count):
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
        return json.load(f)[:count]


def query(native, model, n, sd):
    before = E.minor_faults(native.p.pid)
    r = native.fixed(model, n, sd)
    after = E.minor_faults(native.p.pid)
    return (
        r["cpu_used_at_stop_ns"],
        r["initialization_cpu_ns"],
        r["iterations"],
        r.get("cpu_clock_reads") or 0,
        after - before,
        r["chosen"]["move_id"],
    )


def panel(lane, tag, arms):
    """arms: list of (name, binary, digest, env, model). Returns arrays keyed by field and arm."""
    roots = test_roots(lane, ROOTS)
    names = [a[0] for a in arms]
    fields = ("cpu", "init", "iters", "reads", "faults", "chosen")
    data = {
        (f, n): np.zeros((ROOTS, len(BUDGETS), REPEATS), dtype=np.int64)
        for f in fields
        for n in names
    }
    natives, lives, load = {}, {}, []
    try:
        for name, binary, digest, env, model in arms:
            E.bind_binary(binary, digest, kernel="transposed", extra_env=env)
            natives[name] = E.Native(OUT / "logs" / f"{lane}-{tag}-{name}.jsonl")
            natives[name].open(lane, roots[0]["history"], features=False)
            natives[name].fixed(model, 8, E.seed("timing161-warm", lane, name))
        models = {a[0]: a[4] for a in arms}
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
                            models[name],
                            n,
                            E.seed("timing161", lane, root["id"], n, rep),
                        )
                        for f, v in zip(fields, out):
                            data[(f, name)][i, j, rep] = v
            for name in names:
                natives[name].forget()
    finally:
        for name, nat in natives.items():
            lives[name] = nat.close()
    arrays = {f"{f}__{n}": v for (f, n), v in data.items()}
    arrays["load"] = np.asarray(load)
    return arrays, lives, [r["id"] for r in roots], [r["game"] for r in roots]


def timing_lane(lane):
    final = OUT / f"{lane}.npz"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    frozen = str(E.frozen_model(lane))
    bundle = [(n, b, d, env, frozen) for n, b, d, env in BUNDLE_ARMS]
    c04 = E.RUN / "learning161" / "c04" / lane
    widths = [
        (
            f"w{h}",
            E.BINARY161,
            None,
            {"QUARTZ161_V2": "1"},
            str(c04 / f"L_w{h}_s1595101.bin"),
        )
        for h in WIDTHS
    ]
    a1, lives1, roots, games = panel(lane, "bundle", bundle)
    a2, lives2, _, _ = panel(lane, "widths", widths)
    arrays = {f"bundle__{k}": v for k, v in a1.items()}
    arrays.update({f"widths__{k}": v for k, v in a2.items()})
    final.parent.mkdir(parents=True, exist_ok=True)
    temporary = final.with_name("pending_" + final.name)
    np.savez_compressed(temporary, **arrays)
    temporary.rename(final)
    E.write(
        OUT / f"{lane}.json",
        dict(
            schema="origin161_timing_panel/v1",
            lane=lane,
            roots=roots,
            games=games,
            bundle_arms=[a[0] for a in bundle],
            width_models=[w[4] for w in widths],
            lives=dict(bundle=lives1, widths=lives2),
            npz_sha256=E.sha(final),
            native_cpu_ns=sum(
                v["cpu_ns"] for v in list(lives1.values()) + list(lives2.values())
            ),
            producer_sha256=E.sha(__file__),
        ),
    )
    print("TIMING161", lane, round(float(np.mean(a1["load"])), 1), flush=True)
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
        E.RUN / "cost161" / f"timing-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin161_command_cost/v1",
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
    print("COMMAND161 timing", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
