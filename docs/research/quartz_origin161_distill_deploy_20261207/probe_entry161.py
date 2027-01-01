#!/usr/bin/env python3
"""R03 pilot: per-query entry segment and page faults of the V-on program with and without
allocator residency (direction K), paired and interleaved, on test roots of eight lanes.

Arms (two native processes per lane, same executable and model):
  default    QUARTZ160_V=1
  resident   QUARTZ160_V=1, GLIBC_TUNABLES=RESIDENT (heap pages are kept between queries)
Per query: initialization CPU (receipt), whole query CPU, iterations, minor page faults of the
native process across the query (/proc/PID/stat), chosen move and root visit vector (identity).
usage: probe_entry161.py OUT_NAME [lane ...]
"""

import json
import sys
import time
import gzip

import numpy as np

import engine161 as E

RESIDENT = (
    "glibc.malloc.mmap_threshold=33554432:glibc.malloc.trim_threshold=1073741824:"
    "glibc.malloc.top_pad=67108864"
)
LANES = (
    "tictactoe",
    "gravity_connect4",
    "hex5",
    "go5_cn",
    "gomoku9",
    "chess",
    "go13_cn",
    "go19_cn",
)
BUDGETS = (1, 32, 128)
ROOTS, REPEATS = 16, 3


def query(native, model, n, sd):
    before = E.minor_faults(native.p.pid)
    r = native.fixed(model, n, sd)
    after = E.minor_faults(native.p.pid)
    return dict(
        init_ns=r["initialization_cpu_ns"],
        cpu_ns=r["cpu_used_at_stop_ns"],
        iterations=r["iterations"],
        faults=after - before,
        chosen=r["chosen"]["move_id"],
        visits=[c.get("visits") for c in r.get("root_children", [])]
        if isinstance(r.get("root_children"), list)
        else None,
    )


def lane_probe(lane):
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
        roots = json.load(f)[:ROOTS]
    model = str(E.frozen_model(lane))
    arms = {}
    for name, env in (
        ("default", {"QUARTZ160_V": "1"}),
        ("resident", {"QUARTZ160_V": "1", "GLIBC_TUNABLES": RESIDENT}),
    ):
        E.bind_binary(E.BINARY160, E.BINARY160_SHA, kernel="transposed", extra_env=env)
        arms[name] = E.Native(E.RUN / "probe161" / "logs" / f"{lane}-{name}.jsonl")
    out = {name: [] for name in arms}
    try:
        for name, native in arms.items():  # warm-up, same root for both arms
            native.open(lane, roots[0]["history"], features=False)
            native.fixed(model, 8, E.seed("probe-warm", lane))
        for rep in range(REPEATS):
            order = list(arms) if rep % 2 == 0 else list(arms)[::-1]
            for root in roots:
                for n in BUDGETS:
                    sd = E.seed("probe", lane, root["id"], n)
                    for name in order:
                        native = arms[name]
                        native.open(lane, root["history"], features=False)
                        rec = query(native, model, n, sd)
                        out[name].append(dict(rec, rep=rep, root=root["id"], n=n))
                        native.forget()
    finally:
        lives = {name: native.close() for name, native in arms.items()}
    summary = {}
    for name, recs in out.items():
        for n in BUDGETS:
            sel = [r for r in recs if r["n"] == n]
            summary[f"{name}_N{n}"] = dict(
                init_ms_median=float(np.median([r["init_ns"] for r in sel])) / 1e6,
                init_ms_q90=float(np.percentile([r["init_ns"] for r in sel], 90)) / 1e6,
                cpu_ms_median=float(np.median([r["cpu_ns"] for r in sel])) / 1e6,
                faults_median=float(np.median([r["faults"] for r in sel])),
            )
    same = all(
        a["chosen"] == b["chosen"] and a["iterations"] == b["iterations"]
        for a, b in zip(
            sorted(out["default"], key=lambda r: (r["rep"], r["root"], r["n"])),
            sorted(out["resident"], key=lambda r: (r["rep"], r["root"], r["n"])),
        )
    )
    return dict(
        lane=lane,
        summary=summary,
        identical_choices=same,
        records=out,
        native_cpu_s=sum(v.get("cpu_ns", 0) for v in lives.values()) / 1e9,
    )


def main(name, lanes):
    t0 = time.perf_counter()
    result = {lane: lane_probe(lane) for lane in lanes}
    value = dict(
        schema="origin161_entry_probe/v1",
        resident_tunables=RESIDENT,
        budgets=list(BUDGETS),
        roots=ROOTS,
        repeats=REPEATS,
        lanes=result,
        wall_s=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "probe161" / f"{name}.json", value)
    for lane, r in result.items():
        s = r["summary"]
        print(
            "PROBE161",
            lane,
            "identical",
            r["identical_choices"],
            " ".join(
                f"{k}:init {v['init_ms_median']:.3f}/{v['init_ms_q90']:.3f} cpu {v['cpu_ms_median']:.3f} flt {v['faults_median']:.0f}"
                for k, v in s.items()
                if k.endswith(("N1", "N128"))
            ),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or LANES)
