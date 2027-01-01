#!/usr/bin/env python3
"""Origin160 root-decision evaluation against named 2048-iteration references (C06, C07).

Typed regret = qstar - qhat(chosen) from the reference root action scores (unvisited reference
actions imputed by the reference root value, inherited rule). All searches: mcts_demo160 with the
transposed kernel and package V (value-identical to Origin159, C02).

temp-select  prior temperature tau in {0.8, 1.0, 1.25, 1.6, 2.0}; Origin159 students target F,
             widths {2, 8, 32}, three seeds; N = 8; calibration roots 0-127 (Origin160 references)
temp-test    the selected tau per width (TAU160.json) at N in {8, 32, 128} on the 256 test roots,
             with the Origin159 evaluation seeds, so tau = 1 is the Origin159 result itself
frontier     early-stopped students (rows 2,048 and 4,096; widths 2-32; three seeds) at
             N in {32, 128}: calibration roots 0-127 and the 256 test roots (Origin159 seeds)
"""

import argparse
import gzip
import json
import sys
import time

import numpy as np

import engine160 as E
import research160 as R

L = E.L
OUT = E.RUN / "learning160"
SEEDS = (1595101, 1595103, 1595107)
TAUS = (0.8, 1.0, 1.25, 1.6, 2.0)
TEMP_WIDTHS = (2, 8, 32)
TEMP_TEST_BUDGETS = (8, 32, 128)
FRONTIER_WIDTHS = (2, 4, 8, 16, 32)
FRONTIER_ROWS = (2048, 4096)
FRONTIER_BUDGETS = (32, 128)
CAL_ROOTS = 128


def seed159(*items):
    """The Origin159 evaluation seed of (kind, lane, row id, budget)."""
    return L.stable_seed("origin159", *items)


def calibration_set(lane):
    with gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt") as f:
        rows = json.load(f)[:CAL_ROOTS]
    with gzip.open(OUT / "reference_cal" / f"{lane}.json.gz", "rt") as f:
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


def run_panel(lane, tag, env, models, budgets, rows, ref, seeder):
    """models: list of (name, path). Returns arrays (models, budgets, roots)."""
    E.bind_binary(
        E.BINARY160, R.plan()["binary"]["sha256"], kernel="transposed", extra_env=env
    )
    shape = (len(models), len(budgets), len(rows))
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
                for j, budget in enumerate(budgets):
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


def save(path, arrays, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("pending_" + path.name)
    np.savez_compressed(temporary, **arrays)
    temporary.rename(path)
    E.write(
        path.with_suffix(".json"),
        dict(meta, npz_sha256=E.sha(path), producer_sha256=E.sha(__file__)),
    )


def temp_models(lane):
    return [
        (f"w{h}_F_s{s}", str(E.OUT159 / "models" / lane / f"w{h}_F_s{s}.bin"))
        for h in TEMP_WIDTHS
        for s in SEEDS
    ]


def temp_select_lane(lane):
    R.guard()
    final = OUT / "temperature" / "select" / f"{lane}.npz"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    rows, ref = calibration_set(lane)
    models = temp_models(lane)
    cpu0 = time.process_time_ns()
    stacked, lives = {}, {}
    for tau in TAUS:
        env = {"QUARTZ160_V": "1", "QUARTZ160_PRIOR_TEMPERATURE": repr(tau)}
        arrays, life = run_panel(
            lane,
            f"tsel{tau}",
            env,
            models,
            (8,),
            rows,
            ref,
            lambda l, i, n: E.seed("tempsel", l, i, n),
        )
        lives[str(tau)] = life
        for key, value in arrays.items():
            stacked.setdefault(key, []).append(value)
    arrays = {k: np.stack(v) for k, v in stacked.items()}  # (tau, models, 1, roots)
    save(
        final,
        arrays,
        dict(
            schema="origin160_temperature_select/v1",
            lane=lane,
            family=E.family(lane),
            taus=list(TAUS),
            models=[m[0] for m in models],
            budget=8,
            roots=[r["id"] for r in rows],
            games=[r["game"] for r in rows],
            lives=lives,
            allin_cpu_ns=time.process_time_ns()
            - cpu0
            + sum(v["cpu_ns"] for v in lives.values()),
        ),
    )
    print("TEMPSEL160", lane, flush=True)
    return dict(lane=lane)


def temp_test_lane(lane):
    R.guard()
    final = OUT / "temperature" / "test" / f"{lane}.npz"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    chosen = E.read(OUT / "temperature" / "TAU160.json")["tau_hat"]
    rows, ref = test_set(lane)
    cpu0 = time.process_time_ns()
    groups = {}
    for width in TEMP_WIDTHS:
        tau = float(chosen[str(width)])
        if tau != 1.0:
            groups.setdefault(tau, []).extend(
                (
                    f"w{width}_F_s{s}",
                    str(E.OUT159 / "models" / lane / f"w{width}_F_s{s}.bin"),
                )
                for s in SEEDS
            )
    result, lives = {}, {}
    for tau, models in groups.items():
        env = {"QUARTZ160_V": "1", "QUARTZ160_PRIOR_TEMPERATURE": repr(tau)}
        arrays, life = run_panel(
            lane,
            f"ttest{tau}",
            env,
            models,
            TEMP_TEST_BUDGETS,
            rows,
            ref,
            lambda l, i, n: seed159("eval", l, i, n),
        )
        lives[str(tau)] = life
        for k, (name, _) in enumerate(models):
            result[name] = {key: value[k] for key, value in arrays.items()}
    arrays = {
        f"{name}__{key}": value
        for name, d in result.items()
        for key, value in d.items()
    }
    arrays["placeholder"] = np.zeros(1)
    save(
        final,
        arrays,
        dict(
            schema="origin160_temperature_test/v1",
            lane=lane,
            family=E.family(lane),
            tau_hat=chosen,
            models=sorted(result),
            budgets=list(TEMP_TEST_BUDGETS),
            roots=len(rows),
            games=[r["game"] for r in rows],
            lives=lives,
            seeds="Origin159 eval seeds",
            allin_cpu_ns=time.process_time_ns()
            - cpu0
            + sum(v["cpu_ns"] for v in lives.values()),
        ),
    )
    print("TEMPTEST160", lane, sorted(groups), flush=True)
    return dict(lane=lane)


def frontier_models(lane, rows_list=FRONTIER_ROWS):
    out = []
    for rows in rows_list:
        directory = OUT / "models" / lane / f"rows{rows}"
        training = E.read(directory / "TRAIN160.json")["models"]
        for h in FRONTIER_WIDTHS:
            for s in SEEDS:
                name = f"w{h}_F_r{rows}_es_s{s}"
                path = directory / (name + ".bin")
                if E.sha(path) != training[name]["sha256"]:
                    raise ValueError("student bytes changed: " + name)
                out.append((name, str(path)))
    return out


def frontier_lane(lane, rows):
    """One row size per call (rows 2,048 can run before the 4,096-row students exist)."""
    R.guard()
    final = OUT / "frontier" / f"r{rows}" / f"{lane}.npz"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    models = frontier_models(lane, (rows,))
    cal_rows, cal_ref = calibration_set(lane)
    test_rows, test_ref = test_set(lane)
    cpu0 = time.process_time_ns()
    env = {"QUARTZ160_V": "1"}
    cal, life_cal = run_panel(
        lane,
        "fcal",
        env,
        models,
        FRONTIER_BUDGETS,
        cal_rows,
        cal_ref,
        lambda l, i, n: E.seed("frontier-cal", l, i, n),
    )
    test, life_test = run_panel(
        lane,
        "ftest",
        env,
        models,
        FRONTIER_BUDGETS,
        test_rows,
        test_ref,
        lambda l, i, n: seed159("eval", l, i, n),
    )
    arrays = {f"cal__{k}": v for k, v in cal.items()}
    arrays.update({f"test__{k}": v for k, v in test.items()})
    lives = dict(calibration=life_cal, test=life_test)
    save(
        final,
        arrays,
        dict(
            schema="origin160_frontier_evaluation/v1",
            lane=lane,
            family=E.family(lane),
            models=[m[0] for m in models],
            budgets=list(FRONTIER_BUDGETS),
            calibration_roots=[r["id"] for r in cal_rows],
            calibration_games=[r["game"] for r in cal_rows],
            test_roots=len(test_rows),
            test_games=[r["game"] for r in test_rows],
            lives=lives,
            seeds="calibration: origin160 frontier-cal; test: Origin159 eval seeds",
            allin_cpu_ns=time.process_time_ns()
            - cpu0
            + sum(v["cpu_ns"] for v in lives.values()),
        ),
    )
    print("FRONTIER160", lane, len(models), flush=True)
    return dict(lane=lane)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("temp-select", "temp-test", "frontier"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--lane", action="append")
    parser.add_argument("--rows", type=int, choices=FRONTIER_ROWS)
    args = parser.parse_args()
    selected = args.lane or E.lanes()
    order = sorted(
        selected, key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1)
    )
    import functools

    job = {
        "temp-select": temp_select_lane,
        "temp-test": temp_test_lane,
        "frontier": functools.partial(frontier_lane, rows=args.rows),
    }[args.command]
    value, cost = E.invocation_cost(lambda: R.run_jobs(job, order, args.workers))
    E.write(
        E.RUN / "cost160" / f"{args.command}-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin160_command_cost/v1",
            command=args.command,
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND160", args.command, json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
