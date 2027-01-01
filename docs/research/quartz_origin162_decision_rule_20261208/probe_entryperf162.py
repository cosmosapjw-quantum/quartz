#!/usr/bin/env python3
"""R01 probe: where the entry segment of a CPU-budgeted V2 search goes, idle and under contention.

One process runs K searches with a 1 ns CPU budget on the first 32 go5_cn test roots (frozen hidden-32 network,
QUARTZ161_V2=1): the budget is gone at the first poll, so each query is the entry segment plus the one simulation
of the root-minimum contract. COPIES processes run at once; `perf record` samples copy 0 while it runs.
usage: probe_entryperf162.py COPIES [K]   -> RUN/probe162/entryperf/c{COPIES}.json (+ perf report text)
"""

import gzip
import json
import os
import signal
import statistics as st
import subprocess
import sys
import time

import engine162 as E

OUT = E.RUN / "probe162" / "entryperf"
LANE = "go5_cn"
# ENTRYPERF_DWARF=1: DWARF call graphs (the binary has no frame pointers), outputs tagged _dwarf (R03 attribution)
DWARF = os.environ.get("ENTRYPERF_DWARF") == "1"
CALLGRAPH = ["--call-graph", "dwarf,8192"] if DWARF else ["-g"]
# C05: ENTRYPERF_ARM = v2 (Origin161 executable, QUARTZ161_V2=1; the R01 runs) | lazy (C02 executable, + lazy buckets)
# | v3 (C02 executable, QUARTZ162_V3=1); ENTRYPERF_PERF=0 skips perf (concurrency runs without a profiler)
ARM = os.environ.get("ENTRYPERF_ARM", "v2")
PERF = os.environ.get("ENTRYPERF_PERF", "1") == "1"
TAG = (
    ("_dwarf" if DWARF else "")
    + ("" if ARM == "v2" else "_" + ARM)
    + os.environ.get("ENTRYPERF_SUFFIX", "")
)


def bind():
    if ARM == "v2":
        return E.bind_binary(
            E.BINARY161,
            E.BINARY161_SHA,
            kernel="transposed",
            extra_env={"QUARTZ161_V2": "1"},
        )
    digest = E.read(E.RUN / "native162" / "BUILD162.json")["sha256"]
    env = (
        {"QUARTZ161_V2": "1", "QUARTZ162_LAZY_TT": "1"}
        if ARM == "lazy"
        else {"QUARTZ162_V3": "1"}
    )
    return E.bind_binary(E.BINARY162, digest, kernel="transposed", extra_env=env)


def worker(index, k, copies):
    E.protocol_log("lifetime")
    bind()
    native = E.Native(OUT / "logs" / f"c{copies}{TAG}_{index}.jsonl")
    with gzip.open(E.OUT159 / "data" / LANE / "test.rows.json.gz", "rt") as f:
        rows = json.load(f)[:32]
    frozen = str(E.frozen_model(LANE))
    perf = None
    if index == 0 and PERF:
        perf = subprocess.Popen(
            [
                "perf",
                "record",
                "-F",
                "4999",
                *CALLGRAPH,
                "-o",
                str(OUT / f"c{copies}{TAG}.perf.data"),
                "-p",
                str(native.p.pid),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.5)
    init, used, fields, proc = [], [], [], []
    try:
        for i in range(k):
            native.open(LANE, rows[i % 32]["history"], features=False)
            r = native.cpu(frozen, 1, E.seed("entryperf162", copies, index, i))
            init.append(r["initialization_cpu_ns"])
            used.append(r["cpu_used_at_stop_ns"])
            proc.append(r.get("process_cpu_ns", 0))
            if i % 50 == 0:
                m = r["memory"]
                fields.append(
                    dict(
                        identity=m.get("shared_identity_cpu_ns"),
                        lookup=m.get("lookup_cpu_ns"),
                        capture=m.get("capture_cpu_ns"),
                        lifecycle=m.get("native_lifecycle_cpu_ns"),
                        search=m.get("search_cpu_ns"),
                        process=r.get("process_cpu_ns"),
                        first_sim=r.get("first_simulation_cpu_ns"),
                        rss=m.get("rss_bytes"),
                    )
                )
            native.forget()
    finally:
        if perf is not None:
            perf.send_signal(signal.SIGINT)
            perf.wait()
        life = native.close()
    return dict(
        index=index,
        init_median_ns=st.median(init),
        init_p90_ns=sorted(init)[int(0.9 * len(init))],
        used_median_ns=st.median(used),
        process_median_ns=st.median(proc),
        sampled_fields=fields,
        life=life,
    )


def main(copies, k):
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 3:  # child mode
        print(json.dumps(worker(int(sys.argv[3]), k, copies)), flush=True)
        return
    procs = [
        subprocess.Popen(
            [sys.executable, "-B", __file__, str(copies), str(k), str(i)],
            stdout=subprocess.PIPE,
            text=True,
            cwd=str(E.D),
        )
        for i in range(copies)
    ]
    load0 = open("/proc/loadavg").read().split()[:3]
    results = [json.loads(p.communicate()[0].strip().splitlines()[-1]) for p in procs]
    graph = ["-g", "caller,1,callee,function,percent"] if DWARF else []
    if PERF:
        report = subprocess.run(
            [
                "perf",
                "report",
                "-i",
                str(OUT / f"c{copies}{TAG}.perf.data"),
                "--stdio",
                "--no-children",
                "--sort",
                "symbol",
                "--percent-limit",
                "0.8",
                *graph,
            ],
            capture_output=True,
            text=True,
        ).stdout
        (OUT / f"c{copies}{TAG}.perf.txt").write_text(report)
    E.write(
        OUT / f"c{copies}{TAG}.json",
        dict(
            schema="origin162_entry_perf/v1",
            lane=LANE,
            copies=copies,
            queries=k,
            arm=ARM,
            perf=PERF,
            loadavg_start=load0,
            results=results,
            init_median_over_copies_ns=st.median(r["init_median_ns"] for r in results),
            producer_sha256=E.sha(__file__),
            allin_cpu_ns=sum(r["life"]["cpu_ns"] for r in results),
        ),
    )
    print(
        "ENTRYPERF162",
        copies,
        k,
        st.median(r["init_median_ns"] for r in results),
        flush=True,
    )


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
