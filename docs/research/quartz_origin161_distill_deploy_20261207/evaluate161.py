#!/usr/bin/env python3
"""Origin161 C07 frontier v2: root-decision evaluation of the C04 students against named references.

Typed regret = q* - qhat(chosen) from the reference root action scores (unvisited reference actions take
the reference root value; inherited rule). Every C04 model of a lane (arms L at widths 2-128, LW, KS,
KSW at widths 2-32, three seeds) searches each root at N in {32, 128} with mcts_demo161 and the bundle
QUARTZ161_V2=1 (fixed-N decisions identical to package V, C02). Roots: calibration roots 0-127 with the
Origin160 2,048-iteration references (width selection) and the 256 test roots with the Origin159
references (validation). Seeds: calibration "frontier161-cal" (Origin161 namespace); test roots use the
Origin159 evaluation seeds, as Origin160 did. Model order rotates per root.
"""

import argparse
import gzip
import json
import sys
import time

import numpy as np

import engine161 as E

L = E.L
OUT = E.RUN / "learning161"
BUDGETS = (32, 128)
CAL_ROOTS = 128
ENV = {"QUARTZ161_V2": "1"}


def seed159(*items):
    return L.stable_seed("origin159", *items)


def calibration_set(lane):
    with gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt") as f:
        rows = json.load(f)[:CAL_ROOTS]
    with gzip.open(E.OUT160 / "reference_cal" / f"{lane}.json.gz", "rt") as f:
        ref = json.load(f)["records"]
    assert [r["id"] for r in ref] == [r["id"] for r in rows]
    return rows, ref


def test_set(lane):
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
        rows = json.load(f)
    with gzip.open(E.OUT159 / "reference" / f"{lane}.json.gz", "rt") as f:
        ref = json.load(f)["records"]
    assert [r["id"] for r in ref] == [r["id"] for r in rows]
    return rows, ref


def models_of(lane, tag="c04"):
    d = E.read(OUT / tag / lane / "TRAIN161.json")
    out = []
    for name, rec in sorted(
        d["models"].items(),
        key=lambda kv: (kv[1]["arm"], kv[1]["width"], kv[1]["seed"]),
    ):
        path = OUT / tag / lane / (name + ".bin")
        if E.sha(path) != rec["sha256"]:
            raise ValueError("student bytes changed: " + name)
        out.append((name, str(path)))
    return out


def run_panel(lane, tag, models, rows, ref, seeder):
    E.bind_binary(
        E.BINARY161,
        E.read(E.RUN / "native161" / "BUILD161.json")["sha256"],
        kernel="transposed",
        extra_env=ENV,
    )
    shape = (len(models), len(BUDGETS), len(rows))
    out = dict(
        regret_typed=np.full(shape, np.nan),
        cpu_ns=np.full(shape, -1, dtype=np.int64),
        iterations=np.full(shape, -1, dtype=np.int32),
        chosen=np.full(shape, -1, dtype=np.int64),
        agrees_reference=np.zeros(shape, dtype=bool),
    )
    native = E.Native(OUT / "logs" / "eval" / f"{lane}-{tag}.jsonl")
    try:
        for index, row in enumerate(rows):
            proxy = ref[index]["proxy"]
            qhat = {e["move_id"]: e["qhat"] for e in proxy["typed"]}
            best = ref[index]["chosen"]["move_id"]
            native.open(lane, row["history"], features=False)
            for offset in range(len(models)):
                k = (index + offset) % len(models)
                for j, budget in enumerate(BUDGETS):
                    result = native.fixed(
                        models[k][1], budget, seeder(lane, row["id"], budget)
                    )
                    chosen = result["chosen"]["move_id"]
                    out["regret_typed"][k, j, index] = proxy["qstar"] - qhat[chosen]
                    out["cpu_ns"][k, j, index] = result["cpu_used_at_stop_ns"]
                    out["iterations"][k, j, index] = result["iterations"]
                    out["chosen"][k, j, index] = chosen
                    out["agrees_reference"][k, j, index] = chosen == best
            native.forget()
    finally:
        life = native.close()
    return out, life


def frontier_lane(lane):
    final = OUT / "frontier161" / f"{lane}.npz"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    models = models_of(lane)
    cal_rows, cal_ref = calibration_set(lane)
    test_rows, test_ref = test_set(lane)
    cpu0 = time.process_time_ns()
    cal, life_cal = run_panel(
        lane,
        "fcal",
        models,
        cal_rows,
        cal_ref,
        lambda l, i, n: E.seed("frontier161-cal", l, i, n),
    )
    test, life_test = run_panel(
        lane,
        "ftest",
        models,
        test_rows,
        test_ref,
        lambda l, i, n: seed159("eval", l, i, n),
    )
    arrays = {f"cal__{k}": v for k, v in cal.items()}
    arrays.update({f"test__{k}": v for k, v in test.items()})
    final.parent.mkdir(parents=True, exist_ok=True)
    temporary = final.with_name("pending_" + final.name)
    np.savez_compressed(temporary, **arrays)
    temporary.rename(final)
    lives = dict(calibration=life_cal, test=life_test)
    E.write(
        final.with_suffix(".json"),
        dict(
            schema="origin161_frontier_evaluation/v1",
            lane=lane,
            family=E.family(lane),
            models=[m[0] for m in models],
            budgets=list(BUDGETS),
            switches=ENV,
            calibration_roots=[r["id"] for r in cal_rows],
            calibration_games=[r["game"] for r in cal_rows],
            test_roots=len(test_rows),
            test_games=[r["game"] for r in test_rows],
            lives=lives,
            seeds="calibration: origin161 frontier161-cal; test: Origin159 eval seeds",
            npz_sha256=E.sha(final),
            producer_sha256=E.sha(__file__),
            allin_cpu_ns=time.process_time_ns()
            - cpu0
            + sum(v["cpu_ns"] for v in lives.values()),
        ),
    )
    print("FRONTIER161", lane, len(models), flush=True)
    return dict(lane=lane, models=len(models))


def main():
    import concurrent.futures
    import multiprocessing

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--lane", action="append")
    args = parser.parse_args()
    selected = args.lane or E.lanes()
    order = sorted(
        selected,
        key=lambda lane: (
            -{"go": 3, "gomoku": 2, "chess": 2}.get(E.family(lane), 1)
            * (2 if "19" in lane else 1)
        ),
    )

    def run():
        if args.workers == 1:
            return [frontier_lane(l) for l in order]
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=context
        ) as pool:
            return list(pool.map(frontier_lane, order))

    value, cost = E.invocation_cost(run)
    E.write(
        E.RUN / "cost161" / f"frontier-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin161_command_cost/v1",
            command="frontier",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND161 frontier", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
