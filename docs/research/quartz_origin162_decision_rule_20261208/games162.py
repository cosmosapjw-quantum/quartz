#!/usr/bin/env python3
"""Origin162 C09: terminal games at equal CPU per move (Origin161 C09 protocol), with the per-move entry cost recorded.

Per lane, 16 Origin159 play openings x 2 colours x 3 seeds; CPU budget per move = the Origin160 C09 budget of the lane
(games160/<lane>.json.gz), ply limit as there.
  V3_vs_V2_frozen32   frozen hidden-32 on both sides; candidate = the C02 executable with QUARTZ162_V3=1 (V2 + lazy
                      buckets + hybrid rule); baseline = the Origin161 executable with QUARTZ161_V2=1
  student_V3_vs_L_w32_V3  both sides the C02 executable with QUARTZ162_V3=1; candidate = the C07 deployment student of
                      the lane under the hybrid rule (certified below 32), baseline = L-w32 (same seed); skipped where
                      C07 keeps 32
  V2hybrid_vs_V2_frozen32 (exploratory, added at C05 after the regime panel showed that lazy buckets lower the
                      simulations per budget on large boards): candidate = the C02 executable with QUARTZ161_V2=1 and
                      QUARTZ162_TIE=hybrid (no lazy buckets), baseline = the Origin161 executable with QUARTZ161_V2=1;
                      it separates the rule's effect from the lazy-bucket effect; not part of any frozen criterion
Per move: CPU at stop, iterations and the entry CPU (initialization_cpu_ns) of the side to move. The native rules
decide terminal outcomes; a game reaching the ply limit is censored and kept out of the score.
"""

import argparse
import concurrent.futures
import gzip
import json
import multiprocessing
import os
import sys
import time

import engine162 as E

L = E.L
OPENINGS = 16
SEEDS = (1595101, 1595103, 1595107)
# GAMES162_OUT: output folder under RUN (default games162); the C09 low-load replicate of the entry-dominated lanes
# writes to games162_lowload with fewer workers (same seeds, openings and budgets)
OUT = E.RUN / os.environ.get("GAMES162_OUT", "games162")


def play(natives, models, lane, opening, budget, tag, cap):
    history = list(opening["history"])
    first = natives[1]
    state = first.open(lane, history, features=False)
    first.forget()
    cpu, iterations, entry, over = (
        {1: 0, -1: 0},
        {1: 0, -1: 0},
        {1: [], -1: []},
        {1: 0, -1: 0},
    )
    moves = []
    while len(history) < cap and not state["terminal"]:
        player = state["current_player"]
        native = natives[player]
        native.open(lane, history, features=False)
        result = native.cpu(
            models[player], budget, E.seed("game162", lane, *tag, len(history))
        )
        cpu[player] += result["cpu_used_at_stop_ns"]
        iterations[player] += result["iterations"]
        entry[player].append(result["initialization_cpu_ns"])
        over[player] += result["initialization_cpu_ns"] > budget
        chosen = result["chosen"]["move_id"]
        moves.append(chosen)
        state = native.step(chosen, features=False)
        history = list(state["history"])
        native.forget()
    return state, moves, cpu, iterations, entry, over


def record(matchup, cand, base, seed, index, side, state, moves, cpu, its, entry, over):
    outcome = L.outcome_record(state, side, "ply_limit")
    med = lambda v: sorted(v)[len(v) // 2] if v else 0
    return dict(
        matchup=matchup,
        candidate=cand,
        baseline=base,
        seed=seed,
        opening=index,
        candidate_player=side,
        plies=len(moves),
        status=outcome["status"],
        candidate_outcome=outcome["candidate_outcome"],
        stop_reason=outcome["stop_reason"],
        moves=moves,
        search_cpu_ns=dict(candidate=cpu[side], baseline=cpu[-side]),
        iterations=dict(candidate=its[side], baseline=its[-side]),
        entry_median_ns=dict(candidate=med(entry[side]), baseline=med(entry[-side])),
        entry_over_budget_moves=dict(candidate=over[side], baseline=over[-side]),
    )


def lane_games(lane):
    final = OUT / f"{lane}.json.gz"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    openings = E.read(E.OUT159 / "data" / lane / "play.json")[:OPENINGS]
    with gzip.open(E.RUN160 / "games160" / f"{lane}.json.gz", "rt") as f:
        old = json.load(f)
    budget, cap = int(old["cpu_budget_ns"]), int(old["ply_limit"])
    deploy = E.read(E.RUN / "learning162" / "STUDENTS162.json")["rules"]["hybrid"][
        "deploy"
    ][lane]
    d162 = E.read(E.RUN / "native162" / "BUILD162.json")["sha256"]
    records, lives = [], {}
    cpu0, wall0, load0 = (
        time.process_time_ns(),
        time.perf_counter_ns(),
        os.getloadavg()[0],
    )
    frozen = str(E.frozen_model(lane))
    E.bind_binary(
        E.BINARY162, d162, kernel="transposed", extra_env={"QUARTZ162_V3": "1"}
    )
    v3 = E.Native(OUT / "logs" / f"{lane}-v3.jsonl")
    E.bind_binary(
        E.BINARY162,
        d162,
        kernel="transposed",
        extra_env={"QUARTZ161_V2": "1", "QUARTZ162_TIE": "hybrid"},
    )
    v2h = E.Native(OUT / "logs" / f"{lane}-v2h.jsonl")
    E.bind_binary(
        E.BINARY161,
        E.BINARY161_SHA,
        kernel="transposed",
        extra_env={"QUARTZ161_V2": "1"},
    )
    v2 = E.Native(OUT / "logs" / f"{lane}-v2.jsonl")
    try:
        for seed in SEEDS:
            for index, opening in enumerate(openings):
                for side in (1, -1):
                    out = play(
                        {side: v3, -side: v2},
                        {1: frozen, -1: frozen},
                        lane,
                        opening,
                        budget,
                        ("V3", seed, index, side),
                        cap,
                    )
                    records.append(
                        record("V3_vs_V2_frozen32", "V3", "V2", seed, index, side, *out)
                    )
                    out = play(
                        {side: v2h, -side: v2},
                        {1: frozen, -1: frozen},
                        lane,
                        opening,
                        budget,
                        ("V2H", seed, index, side),
                        cap,
                    )
                    records.append(
                        record(
                            "V2hybrid_vs_V2_frozen32",
                            "V2hybrid",
                            "V2",
                            seed,
                            index,
                            side,
                            *out,
                        )
                    )
        if deploy["width"] < 32:
            directory = E.OUT161 / "c04" / lane
            for seed in SEEDS:
                cand = str(
                    directory / f"{deploy['arm']}_w{deploy['width']}_s{seed}.bin"
                )
                base = str(directory / f"L_w32_s{seed}.bin")
                for index, opening in enumerate(openings):
                    for side in (1, -1):
                        out = play(
                            {1: v3, -1: v3},
                            {side: cand, -side: base},
                            lane,
                            opening,
                            budget,
                            ("S", seed, index, side),
                            cap,
                        )
                        records.append(
                            record(
                                "student_V3_vs_L_w32_V3",
                                f"{deploy['arm']}_w{deploy['width']}",
                                "L_w32",
                                seed,
                                index,
                                side,
                                *out,
                            )
                        )
    finally:
        lives["V3"], lives["V2"], lives["V2hybrid"] = (
            v3.close(),
            v2.close(),
            v2h.close(),
        )
    value = dict(
        schema="origin162_games/v1",
        lane=lane,
        family=E.family(lane),
        cpu_budget_ns=budget,
        ply_limit=cap,
        openings=OPENINGS,
        seeds=list(SEEDS),
        deploy=deploy,
        records=records,
        native_processes=lives,
        binaries=dict(V3=d162, V2=E.BINARY161_SHA),
        producer_sha256=E.sha(__file__),
        load_at_start=load0,
        allin_cpu_ns=time.process_time_ns()
        - cpu0
        + sum(v["cpu_ns"] for v in lives.values()),
        wall_ns=time.perf_counter_ns() - wall0,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    temporary = final.with_name("pending_" + final.name)
    with gzip.open(temporary, "wt") as stream:
        json.dump(value, stream)
    temporary.rename(final)
    print(
        "GAMES162",
        lane,
        len(records),
        sum(r["status"] == "completed" for r in records),
        flush=True,
    )
    return dict(lane=lane, games=len(records))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--lane", action="append")
    args = parser.parse_args()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    selected = args.lane or E.lanes()
    order = sorted(
        selected, key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1)
    )

    def run():
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=context
        ) as pool:
            return list(pool.map(lane_games, order))

    value, cost = E.invocation_cost(run)
    command = (
        "games"
        if OUT.name == "games162"
        else "games_" + OUT.name.replace("games162_", "")
    )
    E.write(
        E.RUN / "cost162" / f"{command}-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin162_command_cost/v1",
            command=command,
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND162 games", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
