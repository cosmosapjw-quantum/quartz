#!/usr/bin/env python3
"""Origin160 C05: complete per-iteration CPU of package V, and decisions at equal CPU.

timing   Interleaved paired timing. Per lane and width w in {2, 32} (Origin159 students, target F,
         seed 1595101): three arms, each one native process bound to one executable and one model
         for the whole lane (the first search of each process is a discarded warm-up):
         b159 = mcts_demo159 (transposed), v_off = mcts_demo160 without switches, v_on =
         mcts_demo160 with QUARTZ160_V=1. Test roots 0-63, logical budgets {32, 128}, three
         repeats; for each (root, budget, repeat) the arms run the same seed in rotated order.
         Estimators: min over repeats; paired per-root log-ratios; per-root two-point slope
         (cpu128 - cpu32)/96; root bootstrap within lane; lanes within family; six families equal.
equalcpu Per lane and width: CPU budgets C(N) = median v_off CPU at N in {32, 128} from the timing
         panel; test roots 0-127; v_on and v_off CPU-budgeted searches with the same seed; typed
         regret against the Origin159 named references; iterations reached.
"""

import argparse
import gzip
import json
import os
import sys
import time

import numpy as np

import engine160 as E
import research160 as R

OUT = E.RUN / "timing160"
WIDTHS = (2, 32)
BUDGETS = (32, 128)
REPEATS = 3
ROOTS = 64
EQ_ROOTS = 128
B = 2000
ARMS = [
    ("b159", E.BINARY159, E.BINARY159_SHA, {}),
    ("v_off", E.BINARY160, None, {}),
    ("v_on", E.BINARY160, None, {"QUARTZ160_V": "1"}),
]


def model_path(lane, width):
    return str(E.OUT159 / "models" / lane / f"w{width}_F_s1595101.bin")


def test_roots(lane, count):
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
        return json.load(f)[:count]


def timing_lane(lane):
    final = OUT / "timing" / f"{lane}.npz"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    roots = test_roots(lane, ROOTS)
    names = [a[0] for a in ARMS]
    cpu = {
        (n, w): np.zeros((ROOTS, len(BUDGETS), REPEATS), dtype=np.int64)
        for n in names
        for w in WIDTHS
    }
    iters = {
        (n, w): np.zeros((ROOTS, len(BUDGETS)), dtype=np.int64)
        for n in names
        for w in WIDTHS
    }
    reads = {
        (n, w): np.zeros((ROOTS, len(BUDGETS)), dtype=np.int64)
        for n in names
        for w in WIDTHS
    }
    load, lives = [], {}
    for width in WIDTHS:
        natives = {}
        for name, binary, digest, env in ARMS:
            E.bind_binary(binary, digest, kernel="transposed", extra_env=env)
            natives[name] = E.Native(OUT / "logs" / f"{lane}-{name}-w{width}.jsonl")
        model = model_path(lane, width)
        try:
            for name in names:
                natives[name].open(lane, roots[0]["history"], features=False)
                natives[name].fixed(model, 8, E.seed("timing-warm", lane, name, width))
            for i, root in enumerate(roots):
                for name in names:
                    natives[name].open(lane, root["history"], features=False)
                load.append(os.getloadavg()[0])
                for j, n in enumerate(BUDGETS):
                    for rep in range(REPEATS):
                        shift = (i + j + rep) % len(names)
                        for name in names[shift:] + names[:shift]:
                            r = natives[name].fixed(
                                model,
                                n,
                                E.seed("timing", lane, root["id"], n, rep, width),
                            )
                            cpu[(name, width)][i, j, rep] = r["cpu_used_at_stop_ns"]
                            iters[(name, width)][i, j] = r["iterations"]
                            reads[(name, width)][i, j] = r.get("cpu_clock_reads") or 0
                for name in names:
                    natives[name].forget()
        finally:
            for name, nat in natives.items():
                lives[f"{name}-w{width}"] = nat.close()
    final.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"cpu__{n}__w{w}": cpu[(n, w)] for n, w in cpu}
    arrays.update({f"iters__{n}__w{w}": iters[(n, w)] for n, w in iters})
    arrays.update({f"reads__{n}__w{w}": reads[(n, w)] for n, w in reads})
    arrays["load"] = np.asarray(load)
    temporary = final.with_name("pending_" + final.name)
    np.savez_compressed(temporary, **arrays)
    temporary.rename(final)
    E.write(
        OUT / "timing" / f"{lane}.json",
        dict(
            lane=lane,
            lives=lives,
            roots=[r["id"] for r in roots],
            native_cpu_ns=sum(v["cpu_ns"] for v in lives.values()),
        ),
    )
    print("TIMING160", lane, round(float(np.mean(load)), 1), flush=True)
    return dict(lane=lane)


def budgets_from_timing(lane):
    a = np.load(OUT / "timing" / f"{lane}.npz")
    return {
        w: {
            n: int(np.median(a[f"cpu__v_off__w{w}"].min(axis=2)[:, j]))
            for j, n in enumerate(BUDGETS)
        }
        for w in WIDTHS
    }


def equalcpu_lane(lane):
    final = OUT / "equalcpu" / f"{lane}.json"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    roots = test_roots(lane, EQ_ROOTS)
    with gzip.open(E.OUT159 / "reference" / f"{lane}.json.gz", "rt") as f:
        reference = json.load(f)["records"][:EQ_ROOTS]
    assert [r["id"] for r in reference] == [r["id"] for r in roots]
    budgets = budgets_from_timing(lane)
    records, lives = [], {}
    for width in WIDTHS:
        natives = {}
        for name, binary, digest, env in ARMS[1:]:
            E.bind_binary(binary, digest, kernel="transposed", extra_env=env)
            natives[name] = E.Native(OUT / "logs" / f"eq-{lane}-{name}-w{width}.jsonl")
        model = model_path(lane, width)
        try:
            for name in natives:
                natives[name].open(lane, roots[0]["history"], features=False)
                natives[name].fixed(model, 8, E.seed("eq-warm", lane, name, width))
            for i, root in enumerate(roots):
                proxy = reference[i]["proxy"]
                qhat = {e["move_id"]: e["qhat"] for e in proxy["typed"]}
                for nominal, budget in budgets[width].items():
                    order = (
                        list(natives) if (i + nominal) % 2 == 0 else list(natives)[::-1]
                    )
                    for name in order:
                        natives[name].open(lane, root["history"], features=False)
                        r = natives[name].cpu(
                            model,
                            budget,
                            E.seed("equalcpu", lane, root["id"], nominal, width),
                        )
                        records.append(
                            dict(
                                root=root["id"],
                                game=root["game"],
                                width=width,
                                nominal=nominal,
                                budget_ns=budget,
                                arm=name,
                                iterations=r["iterations"],
                                cpu_ns=r["cpu_used_at_stop_ns"],
                                stop=r["stop_reason"],
                                regret=proxy["qstar"] - qhat[r["chosen"]["move_id"]],
                                reads=r.get("cpu_clock_reads"),
                            )
                        )
                        natives[name].forget()
        finally:
            for name, nat in natives.items():
                lives[f"{name}-w{width}"] = nat.close()
    E.write(
        final,
        dict(
            schema="origin160_equal_cpu_panel/v1",
            lane=lane,
            family=E.family(lane),
            budgets=budgets,
            records=records,
            lives=lives,
            native_cpu_ns=sum(v["cpu_ns"] for v in lives.values()),
        ),
    )
    print("EQUALCPU160", lane, flush=True)
    return dict(lane=lane)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("timing", "equalcpu"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    order = sorted(
        E.lanes(), key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1)
    )
    job = timing_lane if args.command == "timing" else equalcpu_lane
    load0 = os.getloadavg()
    value, cost = E.invocation_cost(lambda: R.run_jobs(job, order, args.workers))
    E.write(
        E.RUN / "cost160" / f"{args.command}-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin160_command_cost/v1",
            command=args.command,
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
            load_at_start=load0,
            load_at_end=os.getloadavg(),
        ),
    )
    print("COMMAND160", args.command, json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
