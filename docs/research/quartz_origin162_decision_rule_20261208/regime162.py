#!/usr/bin/env python3
"""Origin162 C05 (budget contract, R08 G4): regime panel of the V3 bundle against V2, paired (from regime161.py).

Per lane and model m in {frozen hidden-32, width-8 student (F, seed 1595101)}: the Origin160 C08 budgets
C_k (recorded per lane, model and N_k in regime160/<lane>.json), the same 64 test roots and the same search
seeds (Origin160 seed namespace "regime-panel"). Two native processes per (lane, model):
  V2    the Origin161 executable with QUARTZ161_V2=1
  V3    the C02 executable with QUARTZ162_V3=1 (V2 + lazy buckets + hybrid rule)
queried alternately per root (order rotated) so both see the same machine state. Recorded per query:
iterations, CPU at stop, overshoot, initialization CPU, first-simulation CPU, clock reads, stop reason.
Acceptance (R08 G4): for V3, the share of queries above 1.5x budget at most the V2 share on this panel and none
above 3x (the Origin161 thresholds are reported beside it).
"""

import argparse
import gzip
import json
import os
import sys
import time

import engine162 as E

L = E.L
OUT = E.RUN / "regime162"
TARGETS = (8, 32, 128)
ARMS = {"V2": {"QUARTZ161_V2": "1"}, "V3": {"QUARTZ162_V3": "1"}}


def models(lane):
    return {
        "frozen32": str(E.frozen_model(lane)),
        "w8": str(E.OUT159 / "models" / lane / "w8_F_s1595101.bin"),
    }


def test_rows(lane):
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
        return json.load(f)[:64]


def seed160(*items):
    return L.stable_seed("origin160", *items)


def lane_regime(lane):
    final = OUT / f"{lane}.json"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    old = E.read(E.RUN160 / "regime160" / f"{lane}.json")
    rows = test_rows(lane)
    digest = E.read(E.RUN / "native162" / "BUILD162.json")["sha256"]
    binaries = {"V2": (E.BINARY161, E.BINARY161_SHA), "V3": (E.BINARY162, digest)}
    result = dict(
        schema="origin162_regime_panel/v1",
        lane=lane,
        family=E.family(lane),
        arms=ARMS,
        models={},
    )
    lives = {}
    for name, model in models(lane).items():
        budgets = {int(k): int(v) for k, v in old["models"][name]["budgets_ns"].items()}
        natives = {}
        try:
            for arm, env in ARMS.items():
                E.bind_binary(*binaries[arm], kernel="transposed", extra_env=env)
                natives[arm] = E.Native(OUT / "logs" / f"{lane}-{name}-{arm}.jsonl")
                natives[arm].open(lane, rows[0]["history"], features=False)
                natives[arm].fixed(model, 8, E.seed("regime162-warm", lane, name, arm))
            records = {arm: [] for arm in ARMS}
            for i, row in enumerate(rows):
                for arm in ARMS:
                    natives[arm].open(lane, row["history"], features=False)
                for n in TARGETS if i % 2 == 0 else TARGETS[::-1]:
                    arms = list(ARMS) if (i + n) % 2 == 0 else list(ARMS)[::-1]
                    for arm in arms:
                        r = natives[arm].cpu(
                            model,
                            budgets[n],
                            seed160("regime-panel", lane, row["id"], n),
                        )
                        records[arm].append(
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
                                mode=r.get("cpu_poll_mode"),
                                stop=r["stop_reason"],
                            )
                        )
                for arm in ARMS:
                    natives[arm].forget()
        finally:
            for arm, nat in natives.items():
                lives[f"{name}-{arm}"] = nat.close()
        result["models"][name] = dict(budgets_ns=budgets, records=records)
    result.update(
        lives=lives,
        native_cpu_ns=sum(v["cpu_ns"] for v in lives.values()),
        load=os.getloadavg(),
        producer_sha256=E.sha(__file__),
    )
    E.write(final, result)
    print("REGIME162", lane, flush=True)
    return dict(lane=lane)


def main():
    import concurrent.futures
    import multiprocessing

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    order = sorted(
        E.lanes(), key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1)
    )

    def run():
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=context
        ) as pool:
            return list(pool.map(lane_regime, order))

    value, cost = E.invocation_cost(run)
    E.write(
        E.RUN / "cost162" / f"regime-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin162_command_cost/v1",
            command="regime",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND162 regime", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
