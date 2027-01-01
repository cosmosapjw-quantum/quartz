#!/usr/bin/env python3
"""Origin160 C09: terminal games at equal CPU per move.

Matchups per lane, 16 Origin159 play openings x 2 colours x 3 seeds, CPU budget per move
C = median V-off CPU of a 32-iteration search of the width-32 student (C05 timing panel):
  V_on_vs_V_off   frozen hidden-32 model on both sides; candidate = mcts_demo160 with QUARTZ160_V=1
                  (deadline polling), baseline = mcts_demo160 without switches (per-simulation polling)
  frontier_vs_w32 both sides QUARTZ160_V=1; candidate = the C07 frontier-selected width (rows 4,096,
                  early stopped), baseline = width 32 (same rows, stopping rule and seed)
The native rules decide terminal outcomes (learning152.outcome_record); a game reaching the
Origin159 ply limit is censored and kept out of the score.
"""

import argparse
import gzip
import json
import sys
import time

import engine160 as E
import research160 as R
import timing160 as T

L = E.L
OPENINGS = 16
SEEDS = (1595101, 1595103, 1595107)
OUT = E.RUN / "games160"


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
            models[player], budget, E.seed("game160", lane, *tag, len(history))
        )
        cpu[player] += result["cpu_used_at_stop_ns"]
        iterations[player] += result["iterations"]
        chosen = result["chosen"]["move_id"]
        moves.append(chosen)
        state = native.step(chosen, features=False)
        history = list(state["history"])
        native.forget()
    return state, moves, cpu, iterations


def lane_games(lane):
    R.guard()
    final = OUT / f"{lane}.json.gz"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    openings = E.read(E.OUT159 / "data" / lane / "play.json")[:OPENINGS]
    cap = R.ply_limit(lane)
    budget = T.budgets_from_timing(lane)[32][32]
    selected = E.read(E.RUN / "learning160" / "frontier" / "FRONTIER160.json")[
        "selected_width"
    ][lane]
    plan_sha = R.plan()["binary"]["sha256"]
    records, lives = [], {}
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    # matchup 1: V on versus V off, frozen hidden-32 on both sides
    E.bind_binary(
        E.BINARY160, plan_sha, kernel="transposed", extra_env={"QUARTZ160_V": "1"}
    )
    v_on = E.Native(OUT / "logs" / f"{lane}-von.jsonl")
    E.bind_binary(E.BINARY160, plan_sha, kernel="transposed", extra_env={})
    v_off = E.Native(OUT / "logs" / f"{lane}-voff.jsonl")
    frozen = str(E.frozen_model(lane))
    try:
        for seed in SEEDS:
            for index, opening in enumerate(openings):
                for side in (1, -1):
                    natives = {side: v_on, -side: v_off}
                    tag = ("V", seed, index, side)
                    state, moves, cpu, its = play(
                        natives,
                        {1: frozen, -1: frozen},
                        lane,
                        opening,
                        budget,
                        tag,
                        cap,
                    )
                    outcome = L.outcome_record(state, side, "ply_limit")
                    records.append(
                        dict(
                            matchup="V_on_vs_V_off",
                            candidate="V_on",
                            baseline="V_off",
                            seed=seed,
                            opening=index,
                            candidate_player=side,
                            plies=len(moves),
                            status=outcome["status"],
                            candidate_outcome=outcome["candidate_outcome"],
                            stop_reason=outcome["stop_reason"],
                            moves=moves,
                            search_cpu_ns=dict(
                                candidate=cpu[side], baseline=cpu[-side]
                            ),
                            iterations=dict(candidate=its[side], baseline=its[-side]),
                        )
                    )
    finally:
        lives["V_on"], lives["V_off"] = v_on.close(), v_off.close()
    # matchup 2: frontier-selected width versus width 32 (rows 4,096, early stopped), V on
    E.bind_binary(
        E.BINARY160, plan_sha, kernel="transposed", extra_env={"QUARTZ160_V": "1"}
    )
    native = E.Native(OUT / "logs" / f"{lane}-frontier.jsonl")
    directory = E.RUN / "learning160" / "models" / lane / "rows4096"
    try:
        for seed in SEEDS:
            cand = str(directory / f"w{selected}_F_r4096_es_s{seed}.bin")
            base = str(directory / f"w32_F_r4096_es_s{seed}.bin")
            for index, opening in enumerate(openings):
                for side in (1, -1):
                    tag = ("F", seed, index, side)
                    state, moves, cpu, its = play(
                        {1: native, -1: native},
                        {side: cand, -side: base},
                        lane,
                        opening,
                        budget,
                        tag,
                        cap,
                    )
                    outcome = L.outcome_record(state, side, "ply_limit")
                    records.append(
                        dict(
                            matchup="frontier_vs_w32",
                            candidate=f"w{selected}",
                            baseline="w32",
                            seed=seed,
                            opening=index,
                            candidate_player=side,
                            plies=len(moves),
                            status=outcome["status"],
                            candidate_outcome=outcome["candidate_outcome"],
                            stop_reason=outcome["stop_reason"],
                            moves=moves,
                            search_cpu_ns=dict(
                                candidate=cpu[side], baseline=cpu[-side]
                            ),
                            iterations=dict(candidate=its[side], baseline=its[-side]),
                        )
                    )
    finally:
        lives["frontier"] = native.close()
    value = dict(
        schema="origin160_games/v1",
        lane=lane,
        family=E.family(lane),
        cpu_budget_ns=budget,
        ply_limit=cap,
        openings=OPENINGS,
        seeds=list(SEEDS),
        selected_width=selected,
        records=records,
        native_processes=lives,
        producer_sha256=E.sha(__file__),
        plan_sha256=E.sha(R.PLAN),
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
        "GAMES160",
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
    selected = args.lane or E.lanes()
    order = sorted(
        selected, key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1)
    )
    value, cost = E.invocation_cost(lambda: R.run_jobs(lane_games, order, args.workers))
    E.write(
        E.RUN / "cost160" / f"games-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin160_command_cost/v1",
            command="games",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND160 games", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
