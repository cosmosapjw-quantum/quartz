#!/usr/bin/env python3
"""Origin164 C09: low-load equal-CPU terminal games (R07 protocol, NEXT164 §2.2).

Low-load concurrency discipline:
  - 1 worker strictly on the 8 short-budget lanes (tictactoe, gravity_connect4, hex5,
    go5_cn, go9_cn, go9_jp, go9_kr, gomoku7)
  - 2 workers on the remaining 15 lanes
  - Automatic 1-worker low-load retry on ALL 23 lanes (preserving spiked attempt as
    <lane>_attempt1_loadspike.json.gz) whenever baseline median entry >= 0.50 * budget.

Matchup panels (96 games = 16 openings x 2 colours x 3 seeds per lane):
  P1: V4_rep16_vs_V2_frozen32_23   (all 23 lanes: V5/V4_rep16 vs V2_frozen32 — primary NEXT164 §2.2 D3 gate)
  P2: V2hybrid_rep16_vs_V2_rep16_23 (all 23 lanes: universal hybrid rule alone on repaired16_23)
  P3: V2eb_rep16_vs_V2_rep16_23     (all 23 lanes: universal Empirical-Bayes striatal rule eb on repaired16_23)
  P4: SmallNN_evb_w8_vs_frozen_w8 & SmallNN_evb_w16_vs_frozen_w16 (8 REPAIR8_164 lanes x 48 games = 768 games)
"""

import argparse
import concurrent.futures
import gzip
import json
import multiprocessing
import os
import shutil
import sys
import time

import engine164 as E

L = E.L
OPENINGS = 16
IMPACT_OPENINGS = 8  # 8 openings x 2 colours x 3 seeds = 48 games per width per lane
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
OUT = E.RUN / "games164"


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
            models[player], budget, E.seed("game164", lane, *tag, len(history))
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
    if force and final.exists():
        spike_bak = OUT / f"{lane}_attempt1_loadspike.json.gz"
        if not spike_bak.exists():
            shutil.copy2(final, spike_bak)
    E.protocol_log("lifetime")
    openings = E.read(E.OUT159 / "data" / lane / "play.json")[:OPENINGS]
    with gzip.open(E.RUN160 / "games160" / f"{lane}.json.gz", "rt") as f:
        old = json.load(f)
    budget, cap = int(old["cpu_budget_ns"]), int(old["ply_limit"])
    d164 = E.read(E.RUN / "native164" / "BUILD164.json")["sha256"]
    frozen = str(E.frozen_model(lane))
    rep_bin = str(E.repaired_model(lane))
    is_rep16 = lane in E.REPAIR16
    is_rep8_164 = lane in E.REPAIR8_164
    is_go = E.family(lane) == "go"
    pass_id = E.model_identity(E.frozen_model(lane))["n_actions"] - 1 if is_go else -1

    records, lives = [], {}
    cpu0, wall0, load0 = (
        time.process_time_ns(),
        time.perf_counter_ns(),
        os.getloadavg()[0],
    )
    E.bind_binary(
        E.BINARY164, d164, kernel="transposed", extra_env={"QUARTZ164_V5": "1"}
    )
    v5 = E.Native(OUT / "logs" / f"{lane}-v5.jsonl")
    E.bind_binary(
        E.BINARY164,
        d164,
        kernel="transposed",
        extra_env={"QUARTZ161_V2": "1", "QUARTZ162_TIE": "hybrid"},
    )
    v2h = E.Native(OUT / "logs" / f"{lane}-v2h.jsonl")
    E.bind_binary(
        E.BINARY164,
        d164,
        kernel="transposed",
        extra_env={"QUARTZ161_V2": "1", "QUARTZ162_TIE": "eb"},
    )
    v2eb = E.Native(OUT / "logs" / f"{lane}-v2eb.jsonl")
    E.bind_binary(
        E.BINARY163,
        E.BINARY163_SHA,
        kernel="transposed",
        extra_env={"QUARTZ161_V2": "1"},
    )
    v2 = E.Native(OUT / "logs" / f"{lane}-v2.jsonl")

    for nat in (v5, v2h, v2eb, v2):
        nat.open(lane, openings[0]["history"], features=False)
        nat.fixed(frozen, 8, E.seed("game164-warm", lane))
        nat.forget()

    imp_dir = E.RUN / "models164" / "impact_students"
    try:
        for seed in SEEDS:
            for index, opening in enumerate(openings):
                for side in (1, -1):
                    # P1: V5/V4_rep16 vs V2_frozen32 (note V5 is move-identical to V4 via I8)
                    out = play(
                        {side: v5, -side: v2},
                        {side: rep_bin, -side: frozen},
                        lane,
                        opening,
                        budget,
                        ("P1", seed, index, side),
                        cap,
                        pass_id,
                    )
                    records.append(
                        record(
                            "V4_rep16_vs_V2_frozen32_23",
                            "V4_rep16",
                            "V2_frozen32",
                            seed,
                            index,
                            side,
                            *out,
                        )
                    )
                    # P2: V2hybrid_rep16 vs V2_rep16
                    out = play(
                        {side: v2h, -side: v2},
                        {1: rep_bin, -1: rep_bin},
                        lane,
                        opening,
                        budget,
                        ("P2", seed, index, side),
                        cap,
                        pass_id,
                    )
                    records.append(
                        record(
                            "V2hybrid_rep16_vs_V2_rep16_23",
                            "V2hybrid_rep16",
                            "V2_rep16",
                            seed,
                            index,
                            side,
                            *out,
                        )
                    )
                    # P3: V2eb_rep16 vs V2_rep16 (universal Empirical-Bayes striatal rule)
                    out = play(
                        {side: v2eb, -side: v2},
                        {1: rep_bin, -1: rep_bin},
                        lane,
                        opening,
                        budget,
                        ("P3", seed, index, side),
                        cap,
                        pass_id,
                    )
                    records.append(
                        record(
                            "V2eb_rep16_vs_V2_rep16_23",
                            "V2eb_rep16",
                            "V2_rep16",
                            seed,
                            index,
                            side,
                            *out,
                        )
                    )
                    # P4: Small-NN CLS training impact games on REPAIR8_164 (first 8 openings -> 48 games/width/lane)
                    if is_rep8_164 and index < IMPACT_OPENINGS:
                        for w in (8, 16):
                            m_evb = str(imp_dir / f"repaired_evb_w{w}" / f"{lane}.bin")
                            m_frz = str(
                                imp_dir / f"frozen_teacher_w{w}" / f"{lane}.bin"
                            )
                            out = play(
                                {side: v5, -side: v5},
                                {side: m_evb, -side: m_frz},
                                lane,
                                opening,
                                budget,
                                (f"P4_w{w}", seed, index, side),
                                cap,
                                pass_id,
                            )
                            records.append(
                                record(
                                    f"SmallNN_evb_vs_frozen_w{w}",
                                    f"repaired_evb_w{w}",
                                    f"frozen_teacher_w{w}",
                                    seed,
                                    index,
                                    side,
                                    *out,
                                )
                            )
    finally:
        lives["V5"], lives["V2hybrid"], lives["V2eb"], lives["V2"] = (
            v5.close(),
            v2h.close(),
            v2eb.close(),
            v2.close(),
        )

    by_m = {}
    for rec in records:
        by_m.setdefault(rec["matchup"], []).append(rec["entry_median_ns"]["baseline"])
    base_entry_ratios = {m: sorted(vs)[len(vs) // 2] / budget for m, vs in by_m.items()}
    # Check low-load validity over the 3 primary native V2-baseline panels (P1, P2, P3)
    primary_ratios = {m: r for m, r in base_entry_ratios.items() if m.endswith("_23")}
    max_entry_ratio = max(primary_ratios.values())
    value = dict(
        schema="origin164_games/v1",
        lane=lane,
        family=E.family(lane),
        cpu_budget_ns=budget,
        ply_limit=cap,
        openings=OPENINGS,
        seeds=list(SEEDS),
        repaired16_lane=is_rep16,
        repaired8_164_lane=is_rep8_164,
        baseline_entry_ratio_by_matchup=base_entry_ratios,
        max_baseline_entry_ratio=max_entry_ratio,
        low_load_valid=bool(max_entry_ratio < 0.50),
        replay_note=replay_note,
        records=records,
        native_processes=lives,
        binaries=dict(mcts_demo164=d164, mcts_demo163=E.BINARY163_SHA),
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
        f"GAMES164 {lane}: n={len(records)} max_base_entry={max_entry_ratio:.3f} "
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
        # Phase 1: 8 short-budget lanes strictly 1 worker + auto-retry if co-tenant load spiked
        for l in short_sel:
            r = lane_games(l)
            if not r.get("reused") and not r.get("low_load_valid", True):
                print(
                    f"REPLAY_1W_SHORT {r['lane']} (entry ratio {r['max_baseline_entry_ratio']:.3f} >= 0.50)",
                    flush=True,
                )
                time.sleep(5)
                r = lane_games(
                    r["lane"],
                    force=True,
                    replay_note="replayed_1_worker_after_short_entry_breach",
                )
            results.append(r)
        # Phase 2: remaining 15 lanes at 2 workers + auto-retry at 1 worker if any lane breached 0.50
        if other_sel:
            ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=2, mp_context=ctx
            ) as pool:
                res2 = list(pool.map(lane_games, other_sel))
            for r in res2:
                if not r.get("reused") and not r.get("low_load_valid", True):
                    print(
                        f"REPLAY_1W_OTHER {r['lane']} (entry ratio {r['max_baseline_entry_ratio']:.3f} >= 0.50)",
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
        E.RUN / "cost164" / f"games-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin164_command_cost/v1",
            command="games",
            argv=sys.argv[1:],
            short_workers=1,
            other_workers=2,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND164 games", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
