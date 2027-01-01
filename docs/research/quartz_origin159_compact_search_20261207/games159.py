#!/usr/bin/env python3
"""Origin159 terminal games (M3): narrower students versus the width-32 student.

Per lane: candidate width h in {2,4,8,16} (target F) versus width 32 (target F) with the
same training seed on both sides, 16 Origin159 play openings x 2 colours x 3 seeds; plus
two diagnostic pairings against the frozen h=32 model (student w32 and w8, seed-matched).
Both players search with N_MOVE logical iterations per move (transposed kernel, fresh
memory each move) in one native session; the native rules decide terminal outcomes
(learning152.outcome_record). The Origin159 generation ply limit applies; a game that
reaches it is censored and kept out of the score.
"""

import argparse
import gzip
import json
import sys
import time

import engine159 as E
import research159 as R

L = E.L
N_MOVE = 32
OPENINGS = 16
SEEDS = (1595101, 1595103, 1595107)
PAIRINGS = [(f"w{h}_F", "w32_F") for h in (2, 4, 8, 16)] + [
    ("w32_F", "frozen32"),
    ("w8_F", "frozen32"),
]


def model_path(lane, name, seed):
    if name == "frozen32":
        return str(E.frozen_model(lane))
    width, target = name.split("_")
    return str(R.OUT / "models" / lane / f"{width}_{target}_s{seed}.bin")


def play(native, lane, opening, models, tag, cap):
    state = native.open(lane, opening["history"], features=False)
    moves, cpu, iterations = [], {1: 0, -1: 0}, {1: 0, -1: 0}
    while len(state["history"]) < cap and not state["terminal"]:
        player = state["current_player"]
        result = native.fixed(
            models[player], N_MOVE, E.seed("game", lane, *tag, len(state["history"]))
        )
        cpu[player] += result["cpu_used_at_stop_ns"]
        iterations[player] += result["iterations"]
        chosen = result["chosen"]["move_id"]
        if sum(m["move_id"] == chosen for m in state["legal"]) != 1:
            raise ValueError("search chose an illegal or ambiguous move")
        moves.append(chosen)
        state = native.step(chosen, features=False)
        native.forget()
    return state, moves, cpu, iterations


def lane_games(lane):
    R.guard()
    R.bind()
    final = R.OUT / "games" / (lane + ".json.gz")
    if final.exists():
        return dict(lane=lane, reused=True)
    openings = E.read(R.OUT / "data" / lane / "play.json")[:OPENINGS]
    cap = R.ply_limit(lane)
    native = E.Native(R.OUT / "logs" / "games" / f"{lane}.jsonl")
    records = []
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    try:
        for candidate, baseline in PAIRINGS:
            for seed in SEEDS:
                for index, opening in enumerate(openings):
                    for side in (1, -1):
                        models = {
                            side: model_path(lane, candidate, seed),
                            -side: model_path(lane, baseline, seed),
                        }
                        tag = (candidate, baseline, seed, index, side)
                        state, moves, cpu, its = play(
                            native, lane, opening, models, tag, cap
                        )
                        outcome = L.outcome_record(state, side, "ply_limit")
                        records.append(
                            dict(
                                candidate=candidate,
                                baseline=baseline,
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
                                iterations=dict(
                                    candidate=its[side], baseline=its[-side]
                                ),
                            )
                        )
                        native.forget()
    finally:
        life = native.close()
    value = dict(
        schema="origin159_games/v1",
        lane=lane,
        family=E.family(lane),
        n_move=N_MOVE,
        ply_limit=cap,
        openings=OPENINGS,
        seeds=list(SEEDS),
        pairings=PAIRINGS,
        records=records,
        native_process=life,
        producer_sha256=E.sha(__file__),
        plan_sha256=E.sha(R.PLAN),
        allin_cpu_ns=time.process_time_ns() - cpu0 + life["cpu_ns"],
        wall_ns=time.perf_counter_ns() - wall0,
    )
    final.parent.mkdir(parents=True, exist_ok=True)
    temporary = final.with_name("pending_" + final.name)
    with gzip.open(temporary, "wt") as stream:
        json.dump(value, stream)
    temporary.rename(final)
    done = sum(r["status"] == "completed" for r in records)
    print("GAMES159", lane, len(records), "completed", done, flush=True)
    return dict(lane=lane, games=len(records), completed=done)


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
        E.RUN / "cost159" / f"games-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin159_command_cost/v1",
            command="games",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND159 games", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
