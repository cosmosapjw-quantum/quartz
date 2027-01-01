#!/usr/bin/env python3
"""C02 identity panels (R04 I1-I6): the Origin161 executable (V2) versus the C02 executable under each switch.

Fixed-N panel, per lane: the first 32 Origin159 test roots, N in {32, 128}, the frozen hidden-32 network, identical
search seeds. Arms: b161_V2 (published Origin161 executable, QUARTZ161_V2=1); b162_V2 (C02 executable, same switch:
I2); b162_lazy (+QUARTZ162_LAZY_TT=1: I1); b162_last (+QUARTZ162_TIE=last: I3); b162_prior and b162_hybrid
(+QUARTZ162_TIE=prior|hybrid: I4, I6); b162_V3 (QUARTZ162_V3=1 alone: I5). Recorded per query: chosen move, root
visits and Q (exact JSON doubles), root prior, root value, iterations, evaluator calls, table occupancy, retirement
count off the chosen line, and the origin162 receipt.
Replay panel, per lane: the first 16 roots; one CPU-budgeted search at the lane's Origin160 C09 budget under b161_V2
and under b162_lazy, then a fixed-N search with N = the reported iterations under b161_V2 with the same seed (I1 under
a CPU budget; the b161_V2 pair is the control that replay identity holds at all).
"""

import argparse
import gzip
import json
import sys
import time

import engine162 as E

OUT = E.RUN / "identity162"
ROOTS = 32
REPLAY_ROOTS = 16
BUDGETS = (32, 128)
V2 = {"QUARTZ161_V2": "1"}
LAZY = dict(V2, QUARTZ162_LAZY_TT="1")
ARMS = {
    "b161_V2": ("161", V2),
    "b162_V2": ("162", V2),
    "b162_lazy": ("162", LAZY),
    "b162_last": ("162", dict(LAZY, QUARTZ162_TIE="last")),
    "b162_prior": ("162", dict(LAZY, QUARTZ162_TIE="prior")),
    "b162_hybrid": ("162", dict(LAZY, QUARTZ162_TIE="hybrid")),
    "b162_V3": ("162", {"QUARTZ162_V3": "1"}),
}


def binary(tag):
    if tag == "161":
        return E.BINARY161, E.BINARY161_SHA
    return E.BINARY162, E.read(E.RUN / "native162" / "BUILD162.json")["sha256"]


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
        offpath=m.get("retired_offpath_nodes"),
        retired=m.get("retired_nodes"),
        cpu_ns=r["cpu_used_at_stop_ns"],
        origin162=m.get("origin162"),
    )


def lane_panel(lane):
    final = OUT / f"{lane}.json"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    rows = roots(lane, ROOTS)
    frozen = str(E.frozen_model(lane))
    result = dict(
        schema="origin162_identity_panel/v1",
        lane=lane,
        arms={},
        replay={},
        binary161_sha256=E.BINARY161_SHA,
        binary162_sha256=binary("162")[1],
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
                        E.seed("identity162", lane, row["id"], budget),
                        scores=True,
                    )
                    records.append(record(r, row, budget))
                    native.forget()
        finally:
            lives[arm] = native.close()
        result["arms"][arm] = records
    budget_ns = budget_of(lane)
    for arm in ("b161_V2", "b162_lazy"):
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
                    E.seed("identity162-replay", lane, row["id"]),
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
                    E.seed("identity162-replay", lane, row["id"]),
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
    print("IDENTITY162", lane, flush=True)
    return dict(lane=lane)


def main():
    import concurrent.futures
    import multiprocessing

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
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
        E.RUN / "cost162" / f"identity-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin162_command_cost/v1",
            command="identity",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND162 identity", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
