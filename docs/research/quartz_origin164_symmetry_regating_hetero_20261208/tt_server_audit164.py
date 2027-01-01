#!/usr/bin/env python3
"""Origin164 C05 (NEXT164 §2.3 / R08 G5d): long-session multi-TypeId TT_REUSE server audit.

Runs a single persistent mcts_demo164 server process cycling across ALL 23 lanes (all 6 distinct
Rust move TypeIds) for 200 full rounds = 4,600 searches under QUARTZ164_V5=1 + QUARTZ164_TT_PROFILE=1.
Measures per-round VmRSS, VmHWM, thread-local TT_POOL live bytes, hit rate, and cap evictions; also
runs a 20-round control with QUARTZ164_V5=1, QUARTZ163_TT_REUSE=0 to verify rollback zero-pool usage.
Writes RUN/timing164/TT_SERVER_AUDIT164.json.
"""

import gzip
import json
import time
from pathlib import Path

import engine164 as E


def proc_mem_kib(pid):
    rss = hwm = 0
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            rss = int(line.split()[1])
        elif line.startswith("VmHWM:"):
            hwm = int(line.split()[1])
    return rss, hwm


def run_stress(arm, env, rounds):
    E.protocol_log("lifetime")
    b164 = E.read(E.RUN / "native164" / "BUILD164.json")["sha256"]
    E.bind_binary(E.BINARY164, b164, kernel="transposed", extra_env=env)
    lanes = E.lanes()
    # Preload 16 test roots per lane so we rotate across distinct positions
    roots_by_lane = {}
    models_by_lane = {}
    for lane in lanes:
        with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
            roots_by_lane[lane] = json.load(f)[:16]
        models_by_lane[lane] = str(E.repaired_model(lane))

    log_path = E.RUN / "timing164" / "logs" / f"server_audit_{arm}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    native = E.Native(log_path, timeout=180)
    trajectory = []
    max_pool_bytes = 0
    last_stats = {}
    queries = 0
    t0 = time.perf_counter()
    try:
        for rnd in range(1, rounds + 1):
            for lane in lanes:
                row = roots_by_lane[lane][(rnd - 1) % 16]
                native.open(lane, row["history"], features=False)
                r = native.fixed(
                    models_by_lane[lane], 32, E.seed("server_audit164", arm, rnd, lane)
                )
                o164 = r["memory"].get("origin164") or {}
                live = int(o164.get("tt_pool_live_bytes", 0))
                if live > max_pool_bytes:
                    max_pool_bytes = live
                last_stats = o164
                queries += 1
                native.forget()
            if rnd in (1, 5, 10, 20, 40, 80, 120, 160, 200) or rnd == rounds:
                rss, hwm = proc_mem_kib(native.p.pid)
                trajectory.append(
                    dict(
                        round=rnd,
                        queries=queries,
                        vm_rss_mib=round(rss / 1024.0, 2),
                        vm_hwm_mib=round(hwm / 1024.0, 2),
                        pool_live_mib=round(
                            int(last_stats.get("tt_pool_live_bytes", 0))
                            / (1024 * 1024),
                            3,
                        ),
                        pool_hits=int(last_stats.get("tt_pool_hits", 0)),
                        pool_puts=int(last_stats.get("tt_pool_puts", 0)),
                        pool_cap_evicts=int(last_stats.get("tt_pool_cap_evicts", 0)),
                    )
                )
    finally:
        life = native.close()
    stderr_txt = (
        log_path.with_suffix(".jsonl.stderr").read_text()
        if log_path.with_suffix(".jsonl.stderr").exists()
        else ""
    )
    atexit_rec = None
    for line in stderr_txt.splitlines():
        if "quartz164_tt_profile" in line:
            atexit_rec = json.loads(line)["quartz164_tt_profile"]
    r20 = next((x for x in trajectory if x["round"] == 20), trajectory[0])
    r_end = trajectory[-1]
    rss_drift_mib = round(r_end["vm_rss_mib"] - r20["vm_rss_mib"], 2)
    return dict(
        arm=arm,
        rounds=rounds,
        queries=queries,
        wall_s=round(time.perf_counter() - t0, 2),
        cpu_ns=life["cpu_ns"],
        max_pool_bytes=max_pool_bytes,
        max_pool_mib=round(max_pool_bytes / (1024 * 1024), 3),
        cap_mib=round(
            int(last_stats.get("tt_pool_cap_bytes", 32 * 1024 * 1024)) / (1024 * 1024),
            2,
        ),
        rss_round20_mib=r20["vm_rss_mib"],
        rss_final_mib=r_end["vm_rss_mib"],
        rss_drift_r20_to_end_mib=rss_drift_mib,
        vm_hwm_mib=r_end["vm_hwm_mib"],
        final_pool_stats=last_stats,
        atexit_profile=atexit_rec,
        trajectory=trajectory,
    )


def main():
    v5 = run_stress(
        "V5_200rounds", {"QUARTZ164_V5": "1", "QUARTZ164_TT_PROFILE": "1"}, 200
    )
    rb0 = run_stress(
        "V5_rollback0_20rounds",
        {"QUARTZ164_V5": "1", "QUARTZ163_TT_REUSE": "0", "QUARTZ164_TT_PROFILE": "1"},
        20,
    )
    g5d_pass = (
        v5["queries"] == 4600
        and v5["max_pool_bytes"] <= 32 * 1024 * 1024
        and v5["rss_drift_r20_to_end_mib"] <= 16.0
        and v5["final_pool_stats"].get("tt_pool_hits", 0) > 10000
        and rb0["max_pool_bytes"] == 0
        and rb0["final_pool_stats"].get("tt_pool_hits", 0) == 0
    )
    out = dict(
        schema="origin164_tt_server_audit/v1",
        g5d_server_audit_pass=g5d_pass,
        v5_stress=v5,
        rollback0_control=rb0,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "timing164" / "TT_SERVER_AUDIT164.json", out)
    print(
        "TT_SERVER_AUDIT164",
        "PASS" if g5d_pass else "FAIL",
        f"q={v5['queries']} max_pool={v5['max_pool_mib']}MiB rss_drift={v5['rss_drift_r20_to_end_mib']}MiB",
        f"hits={v5['final_pool_stats'].get('tt_pool_hits')} evicts={v5['final_pool_stats'].get('tt_pool_cap_evicts')}",
        f"rb0_pool={rb0['max_pool_bytes']}B",
        flush=True,
    )
    if not g5d_pass:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
