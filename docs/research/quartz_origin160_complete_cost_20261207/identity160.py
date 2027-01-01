#!/usr/bin/env python3
"""C02 identity panel: Origin159 executable versus Origin160 executable under each switch.

Per lane: the first 16 Origin159 test roots, logical budgets N in {32, 128}, models
{frozen hidden-32, width-8 student (target F, seed 1595101)}, identical search seeds.
Arms: b159 (mcts_demo159), b160 default, b160 with each package-V switch, b160 with V.
Recorded per query: chosen move, root action visits and Q (exact JSON doubles), root value,
iterations, evaluator calls, CPU at stop, clock reads and the origin160 receipt block.
"""

import argparse
import gzip
import json
import sys
import time

import engine160 as E

RUN = E.RUN
OUT = RUN / "identity160"
ROOTS = 16
BUDGETS = (32, 128)
ARMS = {
    "b159": (E.BINARY159, E.BINARY159_SHA, {}),
    "b160_default": (E.BINARY160, None, {}),
    "b160_POLL": (E.BINARY160, None, {"QUARTZ160_POLL": "deadline"}),
    "b160_FAST": (E.BINARY160, None, {"QUARTZ160_FAST": "1"}),
    "b160_HASH": (E.BINARY160, None, {"QUARTZ160_HASH": "fx"}),
    "b160_FEATURES": (E.BINARY160, None, {"QUARTZ160_FEATURES": "table"}),
    "b160_V": (E.BINARY160, None, {"QUARTZ160_V": "1"}),
}


def models(lane):
    return {
        "frozen32": str(E.frozen_model(lane)),
        "w8_F_s1595101": str(E.OUT159 / "models" / lane / "w8_F_s1595101.bin"),
    }


def roots(lane):
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as stream:
        return json.load(stream)[:ROOTS]


def lane_panel(lane):
    final = OUT / f"{lane}.json"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    rows = roots(lane)
    result = dict(
        schema="origin160_identity_panel/v1",
        lane=lane,
        arms={},
        binary160_sha256=E.sha(E.BINARY160),
    )
    cpu0 = time.process_time_ns()
    lives = {}
    for arm, (binary, digest, env) in ARMS.items():
        E.bind_binary(binary, digest, kernel="transposed", extra_env=env)
        native = E.Native(OUT / "logs" / f"{lane}_{arm}.jsonl")
        records = []
        try:
            for row in rows:
                for name, model in models(lane).items():
                    for budget in BUDGETS:
                        native.open(lane, row["history"], features=False)
                        r = native.fixed(
                            model,
                            budget,
                            E.seed("identity160", lane, row["id"], name, budget),
                            scores=True,
                        )
                        records.append(
                            dict(
                                root=row["id"],
                                model=name,
                                budget=budget,
                                chosen=r["chosen"]["move_id"],
                                visits=[s["visits"] for s in r["root_action_scores"]],
                                q=[s["q"] for s in r["root_action_scores"]],
                                root_value=r["root_value"],
                                iterations=r["iterations"],
                                evaluator_calls=r["evaluator_calls"],
                                cpu_ns=r["cpu_used_at_stop_ns"],
                                clock_reads=r.get("cpu_clock_reads"),
                                origin160=r["memory"].get("origin160"),
                            )
                        )
                        native.forget()
        finally:
            lives[arm] = native.close()
        result["arms"][arm] = records
    result["native_processes"] = lives
    result["allin_cpu_ns"] = (
        time.process_time_ns() - cpu0 + sum(v["cpu_ns"] for v in lives.values())
    )
    E.write(final, result)
    print("IDENTITY160", lane, flush=True)
    return dict(lane=lane)


def main():
    import research160 as R

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    order = sorted(
        E.lanes(), key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1)
    )
    value, cost = E.invocation_cost(lambda: R.run_jobs(lane_panel, order, args.workers))
    E.write(
        RUN / "cost160" / f"identity-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin160_command_cost/v1",
            command="identity",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND160 identity", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
