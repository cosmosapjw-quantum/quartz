#!/usr/bin/env python3
"""Origin165 C05 (R08 G5d): long-session multi-TypeId TT_REUSE server audit under QUARTZ165_V5_EB=1."""

import gzip
import json
import time
from pathlib import Path

import engine165 as E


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
    b165 = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    E.bind_binary(E.BINARY165, b165, kernel="transposed", extra_env=env)
    lanes = E.lanes()
    roots_by_lane = {}
    models_by_lane = {}
    for lane in lanes:
        with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
            roots_by_lane[lane] = json.load(f)[:16]
        models_by_lane[lane] = str(E.repaired_model(lane))

    log_path = E.RUN / "timing165" / "logs" / f"server_audit_{arm}.jsonl"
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
                    models_by_lane[lane], 32, E.seed("server_audit165", arm, rnd, lane)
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
        trajectory=trajectory,
    )


def main():
    def run():
        v5eb = run_stress(
            "V5eb_200rounds", {"QUARTZ165_V5_EB": "1", "QUARTZ164_TT_PROFILE": "1"}, 200
        )
        rb0 = run_stress(
            "V5eb_rollback0_20rounds",
            {
                "QUARTZ165_V5_EB": "1",
                "QUARTZ163_TT_REUSE": "0",
                "QUARTZ164_TT_PROFILE": "1",
            },
            20,
        )
        return v5eb, rb0

    (v5eb, rb0), cost = E.invocation_cost(run)
    g5d_pass = (
        v5eb["queries"] == 4600
        and v5eb["max_pool_bytes"] <= 32 * 1024 * 1024
        and v5eb["rss_drift_r20_to_end_mib"] <= 16.0
        and v5eb["final_pool_stats"].get("tt_pool_hits", 0) > 10000
        and rb0["max_pool_bytes"] == 0
        and rb0["final_pool_stats"].get("tt_pool_hits", 0) == 0
    )
    out = dict(
        schema="origin165_tt_server_audit/v1",
        g5d_server_audit_pass=g5d_pass,
        v5eb_stress=v5eb,
        rollback0_control=rb0,
        cost=cost,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "timing165" / "TT_SERVER_AUDIT165.json", out)
    E.write(
        E.RUN / "cost165" / f"server_audit-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin165_command_cost/v1",
            command="server_audit",
            workers=1,
            cost=cost,
        ),
    )
    print(
        "TT_SERVER_AUDIT165",
        "PASS" if g5d_pass else "FAIL",
        f"q={v5eb['queries']} max_pool={v5eb['max_pool_mib']}MiB rss_drift={v5eb['rss_drift_r20_to_end_mib']}MiB",
        f"hits={v5eb['final_pool_stats'].get('tt_pool_hits')} evicts={v5eb['final_pool_stats'].get('tt_pool_cap_evicts')}",
        f"rb0_pool={rb0['max_pool_bytes']}B",
        flush=True,
    )
    if not g5d_pass:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
