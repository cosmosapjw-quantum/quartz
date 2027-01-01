#!/usr/bin/env python3
"""Origin165 C05 (budget contract, R08 G4): paired regime panel of V5_eb vs V2 on Origin160 C08 budgets."""

import argparse
import concurrent.futures
import gzip
import json
import multiprocessing
import os
import sys
import time

import engine165 as E

L = E.L
OUT = E.RUN / "regime165"
TARGETS = (8, 32, 128)
ARMS = {"V2": {"QUARTZ161_V2": "1"}, "V5_eb": {"QUARTZ165_V5_EB": "1"}}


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
    digest = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    binaries = {"V2": (E.BINARY164, E.BINARY164_SHA), "V5_eb": (E.BINARY165, digest)}
    result = dict(
        schema="origin165_regime_panel/v1",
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
                natives[arm].fixed(model, 8, E.seed("regime165-warm", lane, name, arm))
                natives[arm].forget()
            records = {arm: [] for arm in ARMS}
            for i, row in enumerate(rows):
                for arm in ARMS:
                    natives[arm].open(lane, row["history"], features=False)
                for n in TARGETS if i % 2 == 0 else TARGETS[::-1]:
                    order = list(ARMS) if (i + n) % 2 == 0 else list(ARMS)[::-1]
                    for arm in order:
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
    print("REGIME165", lane, flush=True)
    return dict(lane=lane)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    order = sorted(
        E.lanes(), key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1)
    )

    def run():
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=ctx
        ) as pool:
            return list(pool.map(lane_regime, order))

    value, cost = E.invocation_cost(run)
    E.write(
        E.RUN / "cost165" / f"regime-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin165_command_cost/v1",
            command="regime",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND165 regime", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
