#!/usr/bin/env python3
"""R03 pilot (part 2): entry segment of CPU-budgeted queries against fixed-N queries on the same
roots, for the C09 small-lane budgets, with and without allocator residency. Also replays the C09
game flow (open, cpu, step, forget) on the first opening to see whether the flow changes the entry.
usage: probe_cpu161.py OUT_NAME [lane ...]
"""

import json
import sys
import gzip
import time

import numpy as np

import engine161 as E
from probe_entry161 import RESIDENT

BUDGET_MS = {
    "tictactoe": 0.454347,
    "gravity_connect4": 0.694131,
    "hex5": 0.789089,
    "go5_cn": 0.79998,
}


def run(lane, env_name, env):
    E.bind_binary(E.BINARY160, E.BINARY160_SHA, kernel="transposed", extra_env=env)
    native = E.Native(E.RUN / "probe161" / "logs" / f"cpu-{lane}-{env_name}.jsonl")
    model = str(E.frozen_model(lane))
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
        roots = json.load(f)[:16]
    budget = int(BUDGET_MS[lane] * 1e6)
    recs = dict(fixed32=[], cpu=[], game=[])
    try:
        native.open(lane, roots[0]["history"], features=False)
        native.fixed(model, 8, E.seed("probecpu-warm", lane))
        for root in roots:
            native.open(lane, root["history"], features=False)
            r = native.fixed(model, 32, E.seed("probecpu", lane, root["id"]))
            recs["fixed32"].append(
                (r["initialization_cpu_ns"], r["cpu_used_at_stop_ns"], r["iterations"])
            )
            native.open(lane, root["history"], features=False)
            r = native.cpu(model, budget, E.seed("probecpu", lane, root["id"]))
            recs["cpu"].append(
                (r["initialization_cpu_ns"], r["cpu_used_at_stop_ns"], r["iterations"])
            )
            native.forget()
        # game flow on the first play opening: open, cpu, step, forget per move, as games160.play
        opening = E.read(E.OUT159 / "data" / lane / "play.json")[0]
        history = list(opening["history"])
        state = native.open(lane, history, features=False)
        plies = 0
        while not state["terminal"] and plies < 40:
            native.open(lane, history, features=False)
            r = native.cpu(model, budget, E.seed("probecpu-game", lane, plies))
            recs["game"].append(
                (r["initialization_cpu_ns"], r["cpu_used_at_stop_ns"], r["iterations"])
            )
            state = native.step(r["chosen"]["move_id"], features=False)
            history = list(state["history"])
            native.forget()
            plies += 1
    finally:
        native.close()
    out = {}
    for key, rows in recs.items():
        a = np.asarray(rows, float)
        out[key] = dict(
            n=len(rows),
            init_ms_median=float(np.median(a[:, 0])) / 1e6,
            cpu_ms_median=float(np.median(a[:, 1])) / 1e6,
            cpu_over_budget_median=float(np.median(a[:, 1])) / budget,
            iterations_median=float(np.median(a[:, 2])),
        )
    return out


def main(name, lanes):
    t0 = time.perf_counter()
    result = {}
    for lane in lanes:
        result[lane] = {
            arm: run(lane, arm, env)
            for arm, env in (
                ("default", {"QUARTZ160_V": "1"}),
                ("resident", {"QUARTZ160_V": "1", "GLIBC_TUNABLES": RESIDENT}),
            )
        }
        print("PROBECPU161", lane, json.dumps(result[lane]), flush=True)
    E.write(
        E.RUN / "probe161" / f"{name}.json",
        dict(
            schema="origin161_cpu_entry_probe/v1",
            budgets_ms=BUDGET_MS,
            lanes=result,
            wall_s=time.perf_counter() - t0,
            producer_sha256=E.sha(__file__),
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or list(BUDGET_MS))
