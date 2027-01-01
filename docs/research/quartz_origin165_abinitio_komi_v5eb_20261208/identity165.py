#!/usr/bin/env python3
"""Origin165 C02 identity & rollback panels (R07 I1-I6 + CPU replay): mcts_demo165 vs mcts_demo164.

Fixed-N panels: 23 lanes x 32 test roots x N in {32, 128} = 1,472 queries per arm.
  I1: mcts_demo165 default (unset) vs mcts_demo164 default
  I2: mcts_demo165 V2 vs mcts_demo164 V2
  I3: mcts_demo165 TT_REUSE=1 (32 MiB cap) vs mcts_demo165 V2
  I4: mcts_demo165 QUARTZ165_V5_EB=1 + QUARTZ163_TT_REUSE=0 (tri-state rollback!) vs mcts_demo165 V2 + eb
  I5: mcts_demo165 QUARTZ165_V5_EB=1 + QUARTZ162_TIE=hybrid vs mcts_demo165 QUARTZ164_V5=1
  I6: mcts_demo165 QUARTZ165_V5_EB=1 + QUARTZ164_TT_POOL_CAP_MIB=4 (interleaved 6-family forced eviction)
      + internal tie consistency ({last,prior,q,hybrid,eb}) + V5_EB default == V2 + eb
  Replay: CPU-budgeted deterministic replay (b165_V2 and b165_V5_eb, 23 lanes x 16 roots = 368 queries)
"""

import argparse
import concurrent.futures
import gzip
import json
import multiprocessing
import sys
import time

import engine165 as E

OUT = E.RUN / "identity165"
ROOTS = 32
REPLAY_ROOTS = 16
BUDGETS = (32, 128)
V2 = {"QUARTZ161_V2": "1"}
ARMS = {
    "b164_def": ("164", {}),
    "b165_def": ("165", {}),
    "b164_V2": ("164", V2),
    "b165_V2": ("165", V2),
    "b165_reuse": ("165", dict(V2, QUARTZ163_TT_REUSE="1")),
    "b165_V2_eb": ("165", dict(V2, QUARTZ162_TIE="eb")),
    "b165_V5eb_rb0": ("165", {"QUARTZ165_V5_EB": "1", "QUARTZ163_TT_REUSE": "0"}),
    "b165_V5eb": ("165", {"QUARTZ165_V5_EB": "1"}),
    "b165_V5eb_hyb": ("165", {"QUARTZ165_V5_EB": "1", "QUARTZ162_TIE": "hybrid"}),
    "b165_V5": ("165", {"QUARTZ164_V5": "1"}),
    "b165_tie_last": (
        "165",
        dict(V2, QUARTZ163_TT_REUSE="1", QUARTZ162_TIE="last", QUARTZ164_EB_REPORT="1"),
    ),
    "b165_tie_prior": ("165", dict(V2, QUARTZ163_TT_REUSE="1", QUARTZ162_TIE="prior")),
    "b165_tie_q": ("165", dict(V2, QUARTZ163_TT_REUSE="1", QUARTZ162_TIE="q")),
    "b165_V5eb_cap4": (
        "165",
        {
            "QUARTZ165_V5_EB": "1",
            "QUARTZ164_TT_POOL_CAP_MIB": "4",
            "QUARTZ164_TT_PROFILE": "1",
        },
    ),
}


def binary(tag):
    if tag == "164":
        return E.BINARY164, E.BINARY164_SHA
    return E.BINARY165, E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]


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
        cpu_ns=r["cpu_used_at_stop_ns"],
        origin162=m.get("origin162"),
        origin163=m.get("origin163"),
        origin164=m.get("origin164"),
        origin165=m.get("origin165"),
    )


def lane_panel(lane):
    final = OUT / f"{lane}.json"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    rows = roots(lane, ROOTS)
    frozen = str(E.frozen_model(lane))
    result = dict(
        schema="origin165_identity_panel/v1",
        lane=lane,
        arms={},
        replay={},
        binary164_sha256=E.BINARY164_SHA,
        binary165_sha256=binary("165")[1],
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
                        E.seed("identity165", lane, row["id"], budget),
                        scores=True,
                    )
                    records.append(record(r, row, budget))
                    native.forget()
        finally:
            lives[arm] = native.close()
        result["arms"][arm] = records

    budget_ns = budget_of(lane)
    for arm in ("b165_V2", "b165_V5eb"):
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
                    E.seed("identity165-replay", lane, row["id"]),
                    scores=True,
                )
                cpu_runs.append(record(r, row, budget_ns))
                native.forget()
        finally:
            lives["replay_" + arm] = native.close()
        E.bind_binary(*binary(tag), kernel="transposed", extra_env=env)
        native = E.Native(OUT / "logs" / f"{lane}_replayfixed_{arm}.jsonl")
        fixed_runs = []
        try:
            for row, c in zip(rows[:REPLAY_ROOTS], cpu_runs):
                native.open(lane, row["history"], features=False)
                r = native.fixed(
                    frozen,
                    c["iterations"],
                    E.seed("identity165-replay", lane, row["id"]),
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
    print("IDENTITY165", lane, flush=True)
    return dict(lane=lane)


def run_interleaved_cap4():
    final = OUT / "interleaved_cap4.json"
    if final.exists():
        return E.read(final)
    E.protocol_log("lifetime")
    sample_lanes = (
        "chess",
        "gravity_connect4",
        "go13_cn",
        "gomoku15_omok",
        "hex5",
        "tictactoe",
    )
    queries = []
    for lane in sample_lanes:
        rows = roots(lane, 8)
        for row in rows:
            queries.append((lane, row, str(E.frozen_model(lane))))
    interleaved = [
        queries[f * 8 + r] for _ in range(2) for r in range(8) for f in range(6)
    ]
    out_arms = {}
    for arm, env in (
        ("v2_eb", dict(V2, QUARTZ162_TIE="eb")),
        (
            "v5eb_cap4",
            {
                "QUARTZ165_V5_EB": "1",
                "QUARTZ164_TT_POOL_CAP_MIB": "4",
                "QUARTZ164_TT_PROFILE": "1",
            },
        ),
    ):
        E.bind_binary(*binary("165"), kernel="transposed", extra_env=env)
        native = E.Native(OUT / "logs" / f"interleaved_{arm}.jsonl")
        recs = []
        try:
            for idx, (lane, row, model) in enumerate(interleaved):
                native.open(lane, row["history"], features=False)
                r = native.fixed(
                    model,
                    128,
                    E.seed("identity165-interleaved", idx, lane, row["id"]),
                    scores=True,
                )
                recs.append(record(r, row, 128))
                native.forget()
        finally:
            native.close()
        out_arms[arm] = recs
    mismatches = 0
    max_live = 0
    max_evicts = 0
    for a, b in zip(out_arms["v2_eb"], out_arms["v5eb_cap4"]):
        if (
            a["chosen"],
            a["visits"],
            a["q"],
            a["root_value"],
            a["evaluator_calls"],
        ) != (b["chosen"], b["visits"], b["q"], b["root_value"], b["evaluator_calls"]):
            mismatches += 1
        o164 = b.get("origin164") or {}
        max_live = max(max_live, int(o164.get("tt_pool_live_bytes", 0)))
        max_evicts = max(max_evicts, int(o164.get("tt_pool_cap_evicts", 0)))
    res = dict(
        schema="origin165_interleaved_cap4/v1",
        queries=len(interleaved),
        families=list(sample_lanes),
        mismatches=mismatches,
        cap_bytes=4 * 1024 * 1024,
        max_live_bytes=max_live,
        cap_evicts=max_evicts,
        within_cap=bool(max_live <= 4 * 1024 * 1024),
    )
    E.write(final, res)
    print("INTERLEAVED_CAP4_165", json.dumps(res), flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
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
            vals = list(pool.map(lane_panel, order))
        inter = run_interleaved_cap4()
        return dict(lanes=vals, interleaved=inter)

    value, cost = E.invocation_cost(run)
    E.write(
        E.RUN / "cost165" / f"identity-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin165_command_cost/v1",
            command="identity",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND165 identity", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
