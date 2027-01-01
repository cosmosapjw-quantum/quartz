#!/usr/bin/env python3
"""Origin161 R01 measurement (V on): where the per-iteration CPU of a native search goes (sampled profile).

For each lane, one native process (Origin160 binary with package V, transposed kernel, inherited h = 32 model)
is warmed up on a calibration root; `perf record -p PID` then samples the process while it runs
fixed 512-iteration searches on 64 calibration roots (never test roots). `perf report` gives the
self-time share of every symbol; symbols are grouped by a fixed, declared rule (GROUPS) into
cost terms. LTO inlines aggressively, so a symbol's self time includes the functions inlined into
it; the grouping is by the surviving symbol name.

usage: perf161.py [lane ...]     (default: all 23 lanes)
"""

import gzip
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import engine161 as E

ROOTS, BUDGET, FREQ = 64, 512, 9999
OUT = E.RUN / "perf161"
# Ordered: the first matching pattern decides the group of a symbol.
GROUPS = [
    ("forward", r"forward159|predict_from|SmallNet|sgemv|dot"),
    ("features", r"features|encode_planes|hetero139_nn"),
    ("history_identity", r"HistoryRegistry|History152|registry|memory152"),
    (
        "transposition_table",
        r"TranspositionTable|get_or_create|tt::|key127|prefetch|bind127",
    ),
    (
        "edge_materialization",
        r"materialize|prepare_edge|expand|publish_candidates|allocate_edge_slab|edge_slab",
    ),
    ("selection", r"select|puct|ucb|best_child|virtual_loss"),
    ("backup", r"backup|backprop|update_stats"),
    ("decided_tactics", r"decided|proof1|meta::|tactical|threat|sentinel"),
    (
        "game_rules",
        r"games::|apply_move|undo_move|legal_moves|is_terminal|outcome|liberties|capture|superko|board|zobrist|chess|go::|gomoku|hex|connect4|tictactoe",
    ),
    ("hashing_containers", r"hashbrown|HashMap|HashSet|fnv|siphash|ahash|BTree"),
    (
        "allocation",
        r"malloc|free|realloc|calloc|alloc::|__rust_alloc|__rust_dealloc|memcpy|memmove|memset|_int_|arena",
    ),
    ("synchronisation", r"mutex|Mutex|lock|futex|atomic|parking_lot|RwLock|pthread"),
    ("serialisation_protocol", r"serde|json|Value|fmt::|write_str|parse|ryu|itoa|io::"),
    ("kernel", r"^\[k\]|\[kernel"),
]


def classify(symbol):
    for name, pattern in GROUPS:
        if re.search(pattern, symbol):
            return name
    return "other"


def report(data):
    text = subprocess.run(
        [
            "perf",
            "report",
            "-i",
            str(data),
            "--no-children",
            "--sort",
            "symbol",
            "--stdio",
            "--percent-limit",
            "0.05",
            "--quiet",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    rows = []
    for line in text.splitlines():
        m = re.match(r"\s*([0-9.]+)%\s+(\[[.k]\])\s+(.*)$", line)
        if m:
            rows.append(
                dict(
                    percent=float(m.group(1)),
                    space=m.group(2),
                    symbol=m.group(3).strip(),
                )
            )
    samples = subprocess.run(
        ["perf", "report", "-i", str(data), "--stdio", "--header-only"],
        capture_output=True,
        text=True,
    ).stdout
    n = re.search(r"# Samples: ([0-9.]+[KM]?)", samples) or re.search(
        r"sample[s]?\s*:\s*([0-9]+)", samples
    )
    return rows, (n.group(1) if n else None)


def lane_profile(lane):
    with gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt") as f:
        roots = json.load(f)[:ROOTS]
    E.bind_binary(
        E.BINARY160,
        E.BINARY160_SHA,
        kernel="transposed",
        extra_env={"QUARTZ160_V": "1"},
    )
    model = str(E.frozen_model(lane))
    OUT.mkdir(parents=True, exist_ok=True)
    native = E.Native(OUT / "logs" / f"{lane}.jsonl")
    data = OUT / f"{lane}.perf.data"
    try:
        native.open(lane, roots[0]["history"], features=False)
        native.fixed(model, 8, E.seed("perf-warm", lane))
        perf = subprocess.Popen(
            [
                "perf",
                "record",
                "-F",
                str(FREQ),
                "-p",
                str(native.p.pid),
                "-o",
                str(data),
                "--quiet",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        time.sleep(0.5)
        t0 = time.perf_counter()
        cpu, iterations = 0, 0
        for i, root in enumerate(roots):
            native.open(lane, root["history"], features=False)
            r = native.fixed(model, BUDGET, E.seed("perf", lane, root["id"]))
            cpu += r["cpu_used_at_stop_ns"]
            iterations += r["iterations"]
        wall = time.perf_counter() - t0
        perf.send_signal(signal.SIGINT)
        perf.wait(timeout=60)
    finally:
        life = native.close()
    rows, samples = report(data)
    groups = {}
    for r in rows:
        g = classify(r["symbol"]) if r["space"] == "[.]" else "kernel"
        groups[g] = groups.get(g, 0.0) + r["percent"]
    return dict(
        lane=lane,
        family=E.family(lane),
        roots=len(roots),
        budget=BUDGET,
        iterations=iterations,
        search_cpu_ns=cpu,
        c_iter_ns=cpu / max(iterations, 1),
        wall_seconds=wall,
        samples=samples,
        groups={
            k: round(v, 3) for k, v in sorted(groups.items(), key=lambda kv: -kv[1])
        },
        top=rows[:40],
        native_life=life,
        perf_data_bytes=data.stat().st_size,
    )


def main():
    lanes = sys.argv[1:] or E.lanes()
    results = {}
    t0, c0 = time.perf_counter(), time.process_time()
    for lane in lanes:
        results[lane] = lane_profile(lane)
        g = results[lane]["groups"]
        print(
            "PERF161",
            lane,
            round(results[lane]["c_iter_ns"] / 1e3, 1),
            "us/it",
            json.dumps(dict(list(g.items())[:6])),
            flush=True,
        )
    value = dict(
        schema="origin161_sampled_cost_profile/v1",
        roots=ROOTS,
        budget=BUDGET,
        frequency_hz=FREQ,
        binary=str(E.BINARY160),
        binary_sha256=E.BINARY160_SHA,
        switches={"QUARTZ160_V": "1"},
        kernel="transposed",
        model="inherited h = 32",
        groups_rule=GROUPS,
        lanes=results,
        wall_seconds=time.perf_counter() - t0,
        driver_cpu_seconds=time.process_time() - c0,
        producer_sha256=E.sha(__file__),
        native_cpu_seconds=sum(
            r["native_life"].get("cpu_ns", 0) for r in results.values()
        )
        / 1e9,
        load_at_end=os.getloadavg(),
    )
    name = "PERF161.json" if not sys.argv[1:] else "PERF161_partial.json"
    E.write(OUT / name, value)


if __name__ == "__main__":
    main()
