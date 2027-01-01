#!/usr/bin/env python3
"""Origin161 C09: terminal games at equal CPU per move.

Per lane, 16 Origin159 play openings x 2 colours x 3 seeds; CPU budget per move = the Origin160 C09 budget of
the lane (games160/<lane>.json.gz: median V-off CPU of a 32-iteration width-32 search), ply limit as there.
  V2_vs_V_frozen32  frozen hidden-32 on both sides; candidate = mcts_demo161 with QUARTZ161_V2=1, baseline = the
               Origin160 release (mcts_demo160 with QUARTZ160_V=1)
  best_certified_student_vs_L_w32  both sides mcts_demo161 with QUARTZ161_V2=1; candidate = the C07 deployment student of the
               lane (arm and width certified below 32), baseline = L-w32 (same seed); skipped where C07 keeps 32
The native rules decide terminal outcomes; a game reaching the ply limit is censored and kept out of the score.
"""

import argparse
import concurrent.futures
import gzip
import json
import multiprocessing
import sys
import time

import engine161 as E

L = E.L
OPENINGS = 16
SEEDS = (1595101, 1595103, 1595107)
OUT = E.RUN / "games161"


def play(natives, models, lane, opening, budget, tag, cap):
    history = list(opening["history"])
    first = natives[1]
    state = first.open(lane, history, features=False)
    first.forget()
    cpu, iterations, moves = {1: 0, -1: 0}, {1: 0, -1: 0}, []
    while len(history) < cap and not state["terminal"]:
        player = state["current_player"]
        native = natives[player]
        native.open(lane, history, features=False)
        result = native.cpu(
            models[player], budget, E.seed("game161", lane, *tag, len(history))
        )
        cpu[player] += result["cpu_used_at_stop_ns"]
        iterations[player] += result["iterations"]
        chosen = result["chosen"]["move_id"]
        moves.append(chosen)
        state = native.step(chosen, features=False)
        history = list(state["history"])
        native.forget()
    return state, moves, cpu, iterations


def record(matchup, cand, base, seed, index, side, state, moves, cpu, its):
    outcome = L.outcome_record(state, side, "ply_limit")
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
    deploy = E.read(E.RUN / "learning161" / "frontier161" / "FRONTIER161.json")[
        "per_lane"
    ][lane]["deploy"]
    d161 = E.read(E.RUN / "native161" / "BUILD161.json")["sha256"]
    d160 = E.BINARY160_SHA
    records, lives = [], {}
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    frozen = str(E.frozen_model(lane))
    E.bind_binary(
        E.BINARY161, d161, kernel="transposed", extra_env={"QUARTZ161_V2": "1"}
    )
    v2 = E.Native(OUT / "logs" / f"{lane}-v2.jsonl")
    E.bind_binary(
        E.BINARY160, d160, kernel="transposed", extra_env={"QUARTZ160_V": "1"}
    )
    v160 = E.Native(OUT / "logs" / f"{lane}-v160.jsonl")
    try:
        for seed in SEEDS:
            for index, opening in enumerate(openings):
                for side in (1, -1):
                    out = play(
                        {side: v2, -side: v160},
                        {1: frozen, -1: frozen},
                        lane,
                        opening,
                        budget,
                        ("V2", seed, index, side),
                        cap,
                    )
                    records.append(
                        record(
                            "V2_vs_V_frozen32", "V2", "V160", seed, index, side, *out
                        )
                    )
        if deploy["width"] < 32:
            directory = E.RUN / "learning161" / "c04" / lane
            for seed in SEEDS:
                cand = str(
                    directory / f"{deploy['arm']}_w{deploy['width']}_s{seed}.bin"
                )
                base = str(directory / f"L_w32_s{seed}.bin")
                for index, opening in enumerate(openings):
                    for side in (1, -1):
                        out = play(
                            {1: v2, -1: v2},
                            {side: cand, -side: base},
                            lane,
                            opening,
                            budget,
                            ("S", seed, index, side),
                            cap,
                        )
                        records.append(
                            record(
                                "best_certified_student_vs_L_w32",
                                f"{deploy['arm']}_w{deploy['width']}",
                                "L_w32",
                                seed,
                                index,
                                side,
                                *out,
                            )
                        )
    finally:
        lives["V2"], lives["V160"] = v2.close(), v160.close()
    value = dict(
        schema="origin161_games/v1",
        lane=lane,
        family=E.family(lane),
        cpu_budget_ns=budget,
        ply_limit=cap,
        openings=OPENINGS,
        seeds=list(SEEDS),
        deploy=deploy,
        records=records,
        native_processes=lives,
        binaries=dict(V2=d161, V160=d160),
        producer_sha256=E.sha(__file__),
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
        "GAMES161",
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
    E.write(
        E.RUN / "cost161" / f"games-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin161_command_cost/v1",
            command="games",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND161 games", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
