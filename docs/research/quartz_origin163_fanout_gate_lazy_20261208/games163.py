#!/usr/bin/env python3
"""Origin163 C09: low-load equal-CPU terminal games (R07 protocol, NEXT163 §2.2 & §3).

Low-load concurrency discipline:
  - 1 worker on the 8 entry-sensitive short-budget lanes (tictactoe, gravity_connect4, hex5,
    go5_cn, go9_cn, go9_jp, go9_kr, gomoku7)
  - 2 workers on the remaining 15 lanes
  - Nothing else of Origin163 running beside it
  - Automatic 1-worker replay if co-tenant load pushes baseline V2 median entry >= 0.50 * budget.

Five matchup panels (96 games = 16 openings x 2 colours x 3 seeds per lane):
  M1: V3_vs_V2_frozen32         (23 lanes)
  M2: V2hybrid_vs_V2_frozen32   (23 lanes)
  M3: V4_frozen_vs_V2_frozen32  (23 lanes)
  M4: V4_rep_vs_V2_frozen32     (REPAIR8 lanes; composed with M3 on 15 unchanged lanes in analysis)
  M5: V2hybrid_rep_vs_V2_rep    (REPAIR8 lanes; audits P1c Go13 pass share and post-repair rule)
"""

import argparse
import concurrent.futures
import gzip
import json
import multiprocessing
import os
import sys
import time

import engine163 as E

L = E.L
OPENINGS = 16
SEEDS = (1595101, 1595103, 1595107)
SHORT_LANES = (
    "tictactoe",
    "gravity_connect4",
    "hex5",
    "go5_cn",
    "go9_cn",
    "go9_jp",
    "go9_kr",
    "gomoku7",
)
OUT = E.RUN / "games163"


def play(natives, models, lane, opening, budget, tag, cap, pass_id):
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
    passes, move_cnt = {1: 0, -1: 0}, {1: 0, -1: 0}
    moves = []
    while len(history) < cap and not state["terminal"]:
        player = state["current_player"]
        native = natives[player]
        native.open(lane, history, features=False)
        result = native.cpu(
            models[player], budget, E.seed("game163", lane, *tag, len(history))
        )
        cpu[player] += result["cpu_used_at_stop_ns"]
        iterations[player] += result["iterations"]
        entry[player].append(result["initialization_cpu_ns"])
        over[player] += int(result["initialization_cpu_ns"] > budget)
        chosen = result["chosen"]["move_id"]
        move_cnt[player] += 1
        if pass_id >= 0 and chosen == pass_id:
            passes[player] += 1
        moves.append(chosen)
        state = native.step(chosen, features=False)
        history = list(state["history"])
        native.forget()
    return state, moves, cpu, iterations, entry, over, passes, move_cnt


def record(
    matchup,
    cand,
    base,
    seed,
    index,
    side,
    state,
    moves,
    cpu,
    its,
    entry,
    over,
    passes,
    move_cnt,
):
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
        pass_moves=dict(candidate=passes[side], baseline=passes[-side]),
        total_moves=dict(candidate=move_cnt[side], baseline=move_cnt[-side]),
    )


def lane_games(lane, force=False, replay_note=None):
    final = OUT / f"{lane}.json.gz"
    if final.exists() and not force:
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    openings = E.read(E.OUT159 / "data" / lane / "play.json")[:OPENINGS]
    with gzip.open(E.RUN160 / "games160" / f"{lane}.json.gz", "rt") as f:
        old = json.load(f)
    budget, cap = int(old["cpu_budget_ns"]), int(old["ply_limit"])
    d163 = E.read(E.RUN / "native163" / "BUILD163.json")["sha256"]
    frozen = str(E.frozen_model(lane))
    is_rep = lane in E.REPAIR8
    rep_bin = (
        str(E.RUN / "models163" / "repaired" / f"{lane}.bin") if is_rep else frozen
    )
    is_go = E.family(lane) == "go"
    pass_id = E.model_identity(E.frozen_model(lane))["n_actions"] - 1 if is_go else -1

    records, lives = [], {}
    cpu0, wall0, load0 = (
        time.process_time_ns(),
        time.perf_counter_ns(),
        os.getloadavg()[0],
    )
    E.bind_binary(
        E.BINARY163, d163, kernel="transposed", extra_env={"QUARTZ163_V4": "1"}
    )
    v4 = E.Native(OUT / "logs" / f"{lane}-v4.jsonl")
    E.bind_binary(
        E.BINARY163, d163, kernel="transposed", extra_env={"QUARTZ162_V3": "1"}
    )
    v3 = E.Native(OUT / "logs" / f"{lane}-v3.jsonl")
    E.bind_binary(
        E.BINARY163,
        d163,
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
    # Warm up V4 pool & glibc arena outside timed games
    for nat in (v4, v3, v2h, v2):
        nat.open(lane, openings[0]["history"], features=False)
        nat.fixed(frozen, 8, E.seed("game163-warm", lane))
        nat.forget()
    try:
        for seed in SEEDS:
            for index, opening in enumerate(openings):
                for side in (1, -1):
                    # M1: V3 vs V2 (frozen)
                    out = play(
                        {side: v3, -side: v2},
                        {1: frozen, -1: frozen},
                        lane,
                        opening,
                        budget,
                        ("M1", seed, index, side),
                        cap,
                        pass_id,
                    )
                    records.append(
                        record("V3_vs_V2_frozen32", "V3", "V2", seed, index, side, *out)
                    )
                    # M2: V2hybrid vs V2 (frozen)
                    out = play(
                        {side: v2h, -side: v2},
                        {1: frozen, -1: frozen},
                        lane,
                        opening,
                        budget,
                        ("M2", seed, index, side),
                        cap,
                        pass_id,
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
                    # M3: V4_frozen vs V2 (frozen)
                    out = play(
                        {side: v4, -side: v2},
                        {1: frozen, -1: frozen},
                        lane,
                        opening,
                        budget,
                        ("M3", seed, index, side),
                        cap,
                        pass_id,
                    )
                    records.append(
                        record(
                            "V4_frozen_vs_V2_frozen32",
                            "V4_frozen",
                            "V2",
                            seed,
                            index,
                            side,
                            *out,
                        )
                    )
                    if is_rep:
                        # M4: V4_rep vs V2 (frozen)
                        out = play(
                            {side: v4, -side: v2},
                            {side: rep_bin, -side: frozen},
                            lane,
                            opening,
                            budget,
                            ("M4", seed, index, side),
                            cap,
                            pass_id,
                        )
                        records.append(
                            record(
                                "V4_rep_vs_V2_frozen32",
                                "V4_rep",
                                "V2_frozen",
                                seed,
                                index,
                                side,
                                *out,
                            )
                        )
                        # M5: V2hybrid_rep vs V2_rep (repaired on both sides; audits P1c pass share)
                        out = play(
                            {side: v2h, -side: v2},
                            {1: rep_bin, -1: rep_bin},
                            lane,
                            opening,
                            budget,
                            ("M5", seed, index, side),
                            cap,
                            pass_id,
                        )
                        records.append(
                            record(
                                "V2hybrid_rep_vs_V2_rep",
                                "V2hybrid_rep",
                                "V2_rep",
                                seed,
                                index,
                                side,
                                *out,
                            )
                        )
    finally:
        lives["V4"], lives["V3"], lives["V2hybrid"], lives["V2"] = (
            v4.close(),
            v3.close(),
            v2h.close(),
            v2.close(),
        )

    # Check R07 low-load entry validity across all matchups in this lane
    by_m = {}
    for rec in records:
        by_m.setdefault(rec["matchup"], []).append(rec["entry_median_ns"]["baseline"])
    base_entry_ratios = {m: sorted(vs)[len(vs) // 2] / budget for m, vs in by_m.items()}
    max_entry_ratio = max(base_entry_ratios.values())
    value = dict(
        schema="origin163_games/v1",
        lane=lane,
        family=E.family(lane),
        cpu_budget_ns=budget,
        ply_limit=cap,
        openings=OPENINGS,
        seeds=list(SEEDS),
        repaired_lane=is_rep,
        baseline_entry_ratio_by_matchup=base_entry_ratios,
        max_baseline_entry_ratio=max_entry_ratio,
        low_load_valid=bool(max_entry_ratio < 0.50),
        replay_note=replay_note,
        records=records,
        native_processes=lives,
        binaries=dict(mcts_demo163=d163, mcts_demo161=E.BINARY161_SHA),
        producer_sha256=E.sha(__file__),
        load_at_start=load0,
        load_at_end=os.getloadavg()[0],
        allin_cpu_ns=time.process_time_ns()
        - cpu0
        + sum(v["cpu_ns"] for v in lives.values()),
        wall_ns=time.perf_counter_ns() - wall0,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name("pending_" + final.name)
    with gzip.open(tmp, "wt") as stream:
        json.dump(value, stream)
    tmp.rename(final)
    print(
        f"GAMES163 {lane}: n={len(records)} max_base_entry={max_entry_ratio:.3f} "
        f"valid={value['low_load_valid']} load=({load0:.1f}->{value['load_at_end']:.1f})",
        flush=True,
    )
    return dict(
        lane=lane,
        games=len(records),
        max_baseline_entry_ratio=max_entry_ratio,
        low_load_valid=value["low_load_valid"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lane", action="append")
    args = parser.parse_args()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    selected = args.lane or E.lanes()
    short_sel = [l for l in SHORT_LANES if l in selected]
    other_sel = sorted(
        [l for l in selected if l not in SHORT_LANES],
        key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1),
    )

    def run():
        results = []
        # Phase 1: 8 entry-sensitive short-budget lanes strictly 1 worker at a time
        for l in short_sel:
            results.append(lane_games(l))
        # Phase 2: remaining 15 lanes at 2 workers
        if other_sel:
            ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=2, mp_context=ctx
            ) as pool:
                res2 = list(pool.map(lane_games, other_sel))
            # Auto-replay any lane that breached 0.50 due to co-tenant load strictly at 1 worker
            for r in res2:
                if not r.get("reused") and not r.get("low_load_valid", True):
                    print(
                        f"REPLAY_1W {r['lane']} (entry ratio {r['max_baseline_entry_ratio']:.3f} >= 0.50)",
                        flush=True,
                    )
                    r = lane_games(
                        r["lane"],
                        force=True,
                        replay_note="replayed_1_worker_after_entry_breach",
                    )
                results.append(r)
        return results

    value, cost = E.invocation_cost(run)
    E.write(
        E.RUN / "cost163" / f"games-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin163_command_cost/v1",
            command="games",
            argv=sys.argv[1:],
            short_workers=1,
            other_workers=2,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND163 games", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
