#!/usr/bin/env python3
"""Origin160 C08: prospective regime panel under the root-minimum contract (R08).

Per lane and model m in {frozen hidden-32, width-8 student (F, seed 1595101)}, one native process
with QUARTZ160_V=1 and QUARTZ160_ROOT_MINIMUM=1:
  calibration  calibration roots 64-127, fixed logical N in {8, 32, 128}, two repeats in rotated
               order; per-root OLS slope c_it and intercept c0 on the repeat minimum; q99 over roots;
               repeat jitter = max/min CPU of the two repeats per (root, N)
  budget       C_k = J * (c0_q99 + N_k * c_it_q99), J = q90 of the lane's repeat jitter
  panel        test roots 0-63, CPU-budgeted searches at C_k for N_k in {8, 32, 128}
Recorded per query: iterations, CPU at stop, overshoot, first-simulation CPU, clock reads, stop.
Pass (R10): reach share (iterations >= N_k/2) >= 0.95 for every (model, N_k) pooled over lanes and
zero initialization-only queries.
"""

import argparse
import gzip
import json
import os
import sys
import time

import numpy as np

import engine160 as E
import research160 as R

OUT = E.RUN / "regime160"
CAL_BUDGETS = (8, 32, 128)
TARGETS = (8, 32, 128)
REPEATS = 2
ENV = {"QUARTZ160_V": "1", "QUARTZ160_ROOT_MINIMUM": "1"}


def models(lane):
    return {
        "frozen32": str(E.frozen_model(lane)),
        "w8": str(E.OUT159 / "models" / lane / "w8_F_s1595101.bin"),
    }


def rows(lane, split, start, stop):
    with gzip.open(E.OUT159 / "data" / lane / f"{split}.rows.json.gz", "rt") as f:
        return json.load(f)[start:stop]


def lane_regime(lane):
    R.guard()
    final = OUT / f"{lane}.json"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    E.bind_binary(
        E.BINARY160, R.plan()["binary"]["sha256"], kernel="transposed", extra_env=ENV
    )
    cal_rows, test_rows = rows(lane, "calibration", 64, 128), rows(lane, "test", 0, 64)
    result = dict(
        schema="origin160_regime_panel/v1",
        lane=lane,
        family=E.family(lane),
        env=ENV,
        models={},
    )
    lives = {}
    for name, model in models(lane).items():
        native = E.Native(OUT / "logs" / f"{lane}-{name}.jsonl")
        try:
            native.open(lane, cal_rows[0]["history"], features=False)
            native.fixed(model, 8, E.seed("regime-warm", lane, name))
            cpu = np.zeros((len(cal_rows), len(CAL_BUDGETS), REPEATS), dtype=np.int64)
            for i, row in enumerate(cal_rows):
                native.open(lane, row["history"], features=False)
                for rep in range(REPEATS):
                    order = (
                        list(enumerate(CAL_BUDGETS))
                        if (i + rep) % 2 == 0
                        else list(enumerate(CAL_BUDGETS))[::-1]
                    )
                    for j, n in order:
                        r = native.fixed(
                            model, n, E.seed("regime-cal", lane, row["id"], n, rep)
                        )
                        cpu[i, j, rep] = r["cpu_used_at_stop_ns"]
                native.forget()
            m = cpu.min(axis=2).astype(float)
            x = np.asarray(CAL_BUDGETS, dtype=float)
            fits = np.array(
                [np.polyfit(x, m[i], 1) for i in range(len(cal_rows))]
            )  # slope, intercept
            c_it = float(np.percentile(fits[:, 0], 99))
            c0 = float(np.percentile(np.maximum(fits[:, 1], 0.0), 99))
            jitter = (cpu.max(axis=2) / np.maximum(cpu.min(axis=2), 1)).reshape(-1)
            J = float(np.percentile(jitter, 90))
            budgets = {n: int(round(J * (c0 + n * c_it))) for n in TARGETS}
            records = []
            for i, row in enumerate(test_rows):
                native.open(lane, row["history"], features=False)
                for n in TARGETS if i % 2 == 0 else TARGETS[::-1]:
                    r = native.cpu(
                        model, budgets[n], E.seed("regime-panel", lane, row["id"], n)
                    )
                    records.append(
                        dict(
                            root=row["id"],
                            game=row["game"],
                            target=n,
                            budget_ns=budgets[n],
                            iterations=r["iterations"],
                            cpu_ns=r["cpu_used_at_stop_ns"],
                            overshoot_ns=r["cpu_threshold_overrun_ns"],
                            init_ns=r["initialization_cpu_ns"],
                            first_ns=r.get("first_simulation_cpu_ns"),
                            reads=r.get("cpu_clock_reads"),
                            stop=r["stop_reason"],
                        )
                    )
                native.forget()
        finally:
            lives[name] = native.close()
        result["models"][name] = dict(
            c_it_q99_ns=c_it,
            c0_q99_ns=c0,
            jitter_q90=J,
            budgets_ns=budgets,
            jitter_quantiles={q: float(np.percentile(jitter, q)) for q in (50, 90, 99)},
            calibration_cpu_ns=cpu.tolist(),
            records=records,
        )
    result.update(
        lives=lives,
        native_cpu_ns=sum(v["cpu_ns"] for v in lives.values()),
        load=os.getloadavg(),
    )
    E.write(final, result)
    print("REGIME160", lane, flush=True)
    return dict(lane=lane)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    order = sorted(
        E.lanes(), key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1)
    )
    value, cost = E.invocation_cost(
        lambda: R.run_jobs(lane_regime, order, args.workers)
    )
    E.write(
        E.RUN / "cost160" / f"regime-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin160_command_cost/v1",
            command="regime",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND160 regime", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
