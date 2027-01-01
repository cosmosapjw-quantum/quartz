#!/usr/bin/env python3
"""Origin163 C02 identity panels (R04 I1-I7): mcts_demo163 switches vs mcts_demo161/162 V2.

Fixed-N panel: 23 lanes x 32 test roots x N in {32, 128} = 1,472 queries per arm.
Replay panel (I7): 23 lanes x 16 test roots = 368 CPU-budgeted queries under b161_V2 (control)
and b163_reuse, replayed at fixed N = reported iterations under b161_V2 with identical seed.
"""

import argparse
import concurrent.futures
import gzip
import json
import multiprocessing
import sys
import time

import engine163 as E

OUT = E.RUN / "identity163"
ROOTS = 32
REPLAY_ROOTS = 16
BUDGETS = (32, 128)
V2 = {"QUARTZ161_V2": "1"}
ARMS = {
    "b161_V2": ("161", V2),
    "b162_V2": ("162", V2),
    "b163_V2": ("163", V2),
    "b163_lazy162": ("163", dict(V2, QUARTZ162_LAZY_TT="1")),
    "b163_lazypref": (
        "163",
        dict(V2, QUARTZ162_LAZY_TT="1", QUARTZ163_LAZY_PREFETCH="1"),
    ),
    "b163_reuse": ("163", dict(V2, QUARTZ163_TT_REUSE="1")),
    "b163_reuse_last": ("163", dict(V2, QUARTZ163_TT_REUSE="1", QUARTZ162_TIE="last")),
    "b163_prior": ("163", dict(V2, QUARTZ163_TT_REUSE="1", QUARTZ162_TIE="prior")),
    "b163_hybrid": ("163", dict(V2, QUARTZ162_TIE="hybrid")),
    "b163_V4": ("163", {"QUARTZ163_V4": "1"}),
}


def binary(tag):
    if tag == "161":
        return E.BINARY161, E.BINARY161_SHA
    if tag == "162":
        return E.BINARY162, E.BINARY162_SHA
    return E.BINARY163, E.read(E.RUN / "native163" / "BUILD163.json")["sha256"]


def roots(lane, k):
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as stream:
        return json.load(stream)[:k]


def budget_of(lane):
    with gzip.open(E.RUN160 / "games160" / f"{lane}.json.gz", "rt") as f:
        return int(json.load(f)["cpu_budget_ns"])


def record(r, row, budget):
    m = r["memory"]
    return dict(
        root=row["id"],
        budget=budget,
        chosen=r["chosen"]["move_id"],
        moves=[s["move_id"] for s in r["root_action_scores"]],
        visits=[s["visits"] for s in r["root_action_scores"]],
        q=[s["q"] for s in r["root_action_scores"]],
        prior=[[e["move_id"], e["prob"]] for e in r["root_evaluation"]["policy"]],
        root_value=r["root_value"],
        iterations=r["iterations"],
        evaluator_calls=r["evaluator_calls"],
        tt_slots=m.get("tt_slots_before_drop"),
        source_arena_alive_after_drop=m.get("source_arena_alive_after_drop"),
        offpath=m.get("retired_offpath_nodes"),
        retired=m.get("retired_nodes"),
        cpu_ns=r["cpu_used_at_stop_ns"],
        origin162=m.get("origin162"),
        origin163=m.get("origin163"),
    )


def lane_panel(lane):
    final = OUT / f"{lane}.json"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    rows = roots(lane, ROOTS)
    frozen = str(E.frozen_model(lane))
    result = dict(
        schema="origin163_identity_panel/v1",
        lane=lane,
        arms={},
        replay={},
        binary161_sha256=E.BINARY161_SHA,
        binary162_sha256=E.BINARY162_SHA,
        binary163_sha256=binary("163")[1],
    )
    cpu0, lives = time.process_time_ns(), {}
    for arm, (tag, env) in ARMS.items():
        E.bind_binary(*binary(tag), kernel="transposed", extra_env=env)
        native = E.Native(OUT / "logs" / f"{lane}_{arm}.jsonl")
        records = []
        try:
            for row in rows:
                for budget in BUDGETS:
                    native.open(lane, row["history"], features=False)
                    r = native.fixed(
                        frozen,
                        budget,
                        E.seed("identity163", lane, row["id"], budget),
                        scores=True,
                    )
                    records.append(record(r, row, budget))
                    native.forget()
        finally:
            lives[arm] = native.close()
        result["arms"][arm] = records
    budget_ns = budget_of(lane)
    for arm in ("b161_V2", "b163_reuse"):
        tag, env = ARMS[arm]
        E.bind_binary(*binary(tag), kernel="transposed", extra_env=env)
        native = E.Native(OUT / "logs" / f"{lane}_replay_{arm}.jsonl")
        cpu_runs = []
        try:
            for row in rows[:REPLAY_ROOTS]:
                native.open(lane, row["history"], features=False)
                r = native.cpu(
                    frozen,
                    budget_ns,
                    E.seed("identity163-replay", lane, row["id"]),
                    scores=True,
                )
                cpu_runs.append(record(r, row, budget_ns))
                native.forget()
        finally:
            lives["replay_" + arm] = native.close()
        E.bind_binary(*binary("161"), kernel="transposed", extra_env=V2)
        native = E.Native(OUT / "logs" / f"{lane}_replayfixed_{arm}.jsonl")
        fixed_runs = []
        try:
            for row, c in zip(rows[:REPLAY_ROOTS], cpu_runs):
                native.open(lane, row["history"], features=False)
                r = native.fixed(
                    frozen,
                    c["iterations"],
                    E.seed("identity163-replay", lane, row["id"]),
                    scores=True,
                )
                fixed_runs.append(record(r, row, c["iterations"]))
                native.forget()
        finally:
            lives["replayfixed_" + arm] = native.close()
        result["replay"][arm] = dict(
            cpu=cpu_runs, fixed=fixed_runs, budget_ns=budget_ns
        )
    result["native_processes"] = lives
    result["allin_cpu_ns"] = (
        time.process_time_ns() - cpu0 + sum(v["cpu_ns"] for v in lives.values())
    )
    E.write(final, result)
    print("IDENTITY163", lane, flush=True)
    return dict(lane=lane)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    order = sorted(
        E.lanes(), key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1)
    )

    def run():
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=context
        ) as pool:
            return list(pool.map(lane_panel, order))

    value, cost = E.invocation_cost(run)
    E.write(
        E.RUN / "cost163" / f"identity-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin163_command_cost/v1",
            command="identity",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND163 identity", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
