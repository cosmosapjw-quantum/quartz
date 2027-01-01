#!/usr/bin/env python3
"""Origin163 R03 probe: perf DWARF call-graph profiling of V2 vs Origin162 lazy buckets across all six families
(mcts_demo162, f4b04a4a...), plus exact per-budget decomposition of RUN162/timing162/*.npz.

Writes RUN/probe163/familyperf/FAMILYPERF163.json and per-(lane, arm) .perf.txt files.
"""

import gzip
import json
import os
import re
import signal
import statistics as st
import subprocess
import time
from pathlib import Path

import numpy as np

import engine163 as E

OUT = E.RUN / "probe163" / "familyperf"
# One representative per family plus go5_cn to settle Origin162's 234.5-bucket question
TARGETS = (
    ("tictactoe", 2000),
    ("gravity_connect4", 1600),
    ("hex5", 1200),
    ("chess", 600),
    ("go5_cn", 1000),
    ("go19_cn", 120),
    ("gomoku15_free", 240),
)
ARMS = (
    ("v2", {"QUARTZ161_V2": "1"}),
    ("lazy162", {"QUARTZ161_V2": "1", "QUARTZ162_LAZY_TT": "1"}),
)


def parse_perf(text):
    shares = {}
    for line in text.splitlines():
        m = re.match(r"\s+([0-9.]+)%\s+\[\.\]\s+(.*\S)", line)
        if m:
            shares[m.group(2)[:100]] = float(m.group(1))
    return shares


def group_shares(shares):
    def get(keys):
        return sum(v for k, v in shares.items() if any(s in k for s in keys))

    return dict(
        memset_pct=get(("memset", "__memset")),
        malloc_free_pct=get(
            ("_int_malloc", "_int_free", "malloc", "free", "cfree", "sysmalloc")
        ),
        tt_get_or_create_pct=get(
            ("TranspositionTable", "get_or_create", "probe_locked", "insert_missing")
        ),
        tt_drop_pct=get(("TtBucket", "drop_in_place", "drop_glue")),
        nn_eval_pct=get(
            ("SmallNet", "predict_transposed", "features160", "encode_planes")
        ),
        mcts_core_pct=get(("select", "expand", "backprop", "materialize_edges")),
    )


def profile_one(lane, k, arm, env):
    E.protocol_log("lifetime")
    E.bind_binary(E.BINARY162, E.BINARY162_SHA, kernel="transposed", extra_env=env)
    rows = json.load(gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt"))[
        :32
    ]
    frozen = str(E.frozen_model(lane))
    native = E.Native(OUT / "logs" / f"{lane}_{arm}.jsonl")
    # Warm up one query so first-time heap expansion is outside profile
    native.open(lane, rows[0]["history"], features=False)
    native.fixed(frozen, 128, E.seed("famperf-warm", lane, arm))
    native.forget()
    pdata = OUT / f"{lane}_{arm}.perf.data"
    perf = subprocess.Popen(
        [
            "perf",
            "record",
            "-F",
            "4999",
            "--call-graph",
            "dwarf,8192",
            "-o",
            str(pdata),
            "-p",
            str(native.p.pid),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.35)
    init_ns, stop_ns, proc_ns, bkts = [], [], [], []
    load0 = os.getloadavg()[0]
    try:
        for i in range(k):
            native.open(lane, rows[i % 32]["history"], features=False)
            r = native.fixed(frozen, 128, E.seed("famperf", lane, arm, i))
            init_ns.append(r["initialization_cpu_ns"])
            stop_ns.append(r["cpu_used_at_stop_ns"])
            proc_ns.append(r.get("process_cpu_ns", 0))
            o162 = r["memory"].get("origin162") or {}
            bkts.append(o162.get("tt_materialized_buckets", 256))
            native.forget()
    finally:
        perf.send_signal(signal.SIGINT)
        perf.wait()
        life = native.close()
    rep = subprocess.run(
        [
            "perf",
            "report",
            "-i",
            str(pdata),
            "--stdio",
            "--no-children",
            "--sort",
            "symbol",
            "--percent-limit",
            "0.5",
            "-g",
            "caller,1,callee,function,percent",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    (OUT / f"{lane}_{arm}.perf.txt").write_text(rep)
    if pdata.exists():
        pdata.unlink()  # keep compact text report; avoid multi-hundred-MB perf.data in CAS
    shares = parse_perf(rep)
    top12 = sorted(shares.items(), key=lambda kv: -kv[1])[:12]
    med_i, med_s, med_p = st.median(init_ns), st.median(stop_ns), st.median(proc_ns)
    return dict(
        lane=lane,
        family=E.family(lane),
        arm=arm,
        queries=k,
        load_start=load0,
        init_median_us=med_i / 1e3,
        search_median_us=(med_s - med_i) / 1e3,
        tail_median_us=(med_p - med_s) / 1e3,
        process_median_us=med_p / 1e3,
        buckets_median=float(st.median(bkts)),
        groups=group_shares(shares),
        top12=top12,
        life=life,
    )


def timing162_decomp():
    tdir = E.RUN162 / "timing162"
    out = {}
    for lane in E.lanes():
        a = np.load(tdir / f"{lane}.npz")
        rec = {}
        for j, n in enumerate((32, 128)):
            v2_p = a["process__b162_V2"][:, j].min(1).mean() / 1e3
            lz_p = a["process__b162_lazy"][:, j].min(1).mean() / 1e3
            v2_s = a["stop__b162_V2"][:, j].min(1).mean() / 1e3
            lz_s = a["stop__b162_lazy"][:, j].min(1).mean() / 1e3
            v2_i = np.median(a["init__b162_V2"][:, j], 1).mean() / 1e3
            lz_i = np.median(a["init__b162_lazy"][:, j], 1).mean() / 1e3
            rec[f"N{n}"] = dict(
                buckets_median=float(np.median(a["buckets__b162_lazy"][:, j])),
                v2_init_us=float(v2_i),
                lz_init_us=float(lz_i),
                v2_search_us=float(v2_s - v2_i),
                lz_search_us=float(lz_s - lz_i),
                v2_tail_us=float(v2_p - v2_s),
                lz_tail_us=float(lz_p - lz_s),
                v2_process_us=float(v2_p),
                lz_process_us=float(lz_p),
                v2_over_lz=float(v2_p / lz_p),
            )
        out[lane] = rec
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0, c0 = time.perf_counter(), time.process_time()
    profiles = {}
    native_cpu_ns = 0
    for lane, k in TARGETS:
        profiles[lane] = {}
        for arm, env in ARMS:
            res = profile_one(lane, k, arm, env)
            profiles[lane][arm] = res
            native_cpu_ns += res["life"]["cpu_ns"]
            print(
                "FAMPERF163",
                lane,
                arm,
                f"tot={res['process_median_us']:.0f}us",
                f"init={res['init_median_us']:.0f} srch={res['search_median_us']:.0f} tail={res['tail_median_us']:.0f}",
                {kk: round(vv, 1) for kk, vv in res["groups"].items()},
                flush=True,
            )
    out = dict(
        schema="origin163_family_perf/v1",
        profiles=profiles,
        timing162_decomposition=timing162_decomp(),
        allin_cpu_ns=int((time.process_time() - c0) * 1e9) + native_cpu_ns,
        wall_s=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    E.write(OUT / "FAMILYPERF163.json", out)
    print("FAMILYPERF163_DONE", round(out["wall_s"], 1), "s", flush=True)


if __name__ == "__main__":
    main()
