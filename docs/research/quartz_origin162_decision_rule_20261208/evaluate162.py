#!/usr/bin/env python3
"""Origin162 C06-C07 one-pass re-measurement (R05): the Origin161 C07 panel plus the frozen network, every tie rule
from one search per (model, root, budget).

Per lane: the frozen hidden-32 network and the 66 Origin161 C04 students (L at widths 2-128; LW, KS, KSW at widths
2-32; three seeds); calibration roots 0-127 (Origin160 2,048-iteration references; seeds `frontier161-cal` in the
Origin161 namespace) and the 256 test roots (Origin159 references and evaluation seeds); N in {32, 128}; model order
rotated per root. Executable: the C02 build with QUARTZ161_V2=1, QUARTZ162_LAZY_TT=1, QUARTZ162_TIE=last (V2
decisions, per-rule report). Typed regret per rule = q* - qhat(choice); unvisited reference actions take the reference
root value (inherited rule).
"""

import argparse
import gzip
import json
import sys
import time

import numpy as np

import engine162 as E

L = E.L
OUT = E.RUN / "learning162" / "frontier162"
OUT161 = E.RUN161 / "learning161"
BUDGETS = (32, 128)
CAL_ROOTS = 128
RULES = ("last", "prior", "q", "hybrid")
ENV = {"QUARTZ161_V2": "1", "QUARTZ162_LAZY_TT": "1", "QUARTZ162_TIE": "last"}


def seed159(*items):
    return L.stable_seed("origin159", *items)


def seed161(*items):
    return L.stable_seed("origin161", *items)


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


def models_of(lane):
    d = E.read(OUT161 / "c04" / lane / "TRAIN161.json")
    out = [("frozen", str(E.frozen_model(lane)))]
    for name, rec in sorted(
        d["models"].items(),
        key=lambda kv: (kv[1]["arm"], kv[1]["width"], kv[1]["seed"]),
    ):
        path = OUT161 / "c04" / lane / (name + ".bin")
        if E.sha(path) != rec["sha256"]:
            raise ValueError("student bytes changed: " + name)
        out.append((name, str(path)))
    return out


def run_panel(lane, tag, models, rows, ref, seeder):
    E.bind_binary(
        E.BINARY162,
        E.read(E.RUN / "native162" / "BUILD162.json")["sha256"],
        kernel="transposed",
        extra_env=ENV,
    )
    shape = (len(models), len(BUDGETS), len(rows))
    out = {f"regret_{r}": np.full(shape, np.nan) for r in RULES}
    out.update({f"chosen_{r}": np.full(shape, -1, dtype=np.int64) for r in RULES})
    out.update(
        top=np.full(shape, -1, dtype=np.int32),
        tied=np.full(shape, -1, dtype=np.int32),
        overridden=np.zeros(shape, dtype=bool),
        cpu_ns=np.full(shape, -1, dtype=np.int64),
        iterations=np.full(shape, -1, dtype=np.int32),
    )
    native = E.Native(OUT.parent / "logs" / f"{lane}-{tag}.jsonl")
    try:
        for index, row in enumerate(rows):
            proxy = ref[index]["proxy"]
            qhat = {e["move_id"]: e["qhat"] for e in proxy["typed"]}
            native.open(lane, row["history"], features=False)
            for offset in range(len(models)):
                k = (index + offset) % len(models)
                for j, budget in enumerate(BUDGETS):
                    result = native.fixed(
                        models[k][1], budget, seeder(lane, row["id"], budget)
                    )
                    rep = result["memory"]["origin162"]["decision"]
                    assert (
                        rep["native"] == result["chosen"]["move_id"]
                        and rep["rule"] == "last"
                    )
                    for r in RULES:
                        move = rep[r]
                        out[f"chosen_{r}"][k, j, index] = move
                        out[f"regret_{r}"][k, j, index] = proxy["qstar"] - qhat[move]
                    out["top"][k, j, index] = rep["top"]
                    out["tied"][k, j, index] = rep["tied"]
                    out["overridden"][k, j, index] = rep["overridden"]
                    out["cpu_ns"][k, j, index] = result["cpu_used_at_stop_ns"]
                    out["iterations"][k, j, index] = result["iterations"]
            native.forget()
    finally:
        life = native.close()
    return out, life


def frontier_lane(lane):
    final = OUT / f"{lane}.npz"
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
        lambda l, i, n: seed161("frontier161-cal", l, i, n),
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
            schema="origin162_frontier_evaluation/v1",
            lane=lane,
            family=E.family(lane),
            models=[m[0] for m in models],
            budgets=list(BUDGETS),
            rules=list(RULES),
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
    print("FRONTIER162", lane, len(models), flush=True)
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
        E.RUN / "cost162" / f"frontier-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin162_command_cost/v1",
            command="frontier",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND162 frontier", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
