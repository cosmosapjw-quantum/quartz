#!/usr/bin/env python3
"""Origin159 root-decision evaluation against the named 2048-iteration reference.

For every lane, test root, model and logical-iteration budget the native search
(transposed kernel) returns a chosen move. Its regret is read from the reference
root action scores: typed regret = max_a qhat(a) - qhat(chosen), with unvisited
reference actions imputed by the reference root value (inherited proxy rule), and
the class worst-member regret used by Origin156-158. The direct decision is the
argmax of the model's own root policy (no tree iteration).

Primary models (target F, every width) and the frozen hidden-32 model use all
budgets; secondary target variants use the two middle budgets.
"""

import argparse
import gzip
import json
import sys
import time

import numpy as np

import engine159 as E
import research159 as R

BUDGETS = (8, 22, 32, 90, 128, 358, 512)  # 22/90/358 are the 0.7x points of 32/128/512
SECONDARY = (32, 128)
OUT = R.OUT


def model_table(lane):
    training = E.read(OUT / "models" / lane / "TRAIN159.json")
    rows = [
        dict(
            name="frozen32",
            path=str(E.frozen_model(lane)),
            width=32,
            target="inherited",
            seed=0,
            budgets=list(BUDGETS),
        )
    ]
    for name, record in sorted(training["models"].items()):
        path = OUT / "models" / lane / (name + ".bin")
        if E.sha(path) != record["sha256"]:
            raise ValueError("student bytes changed: " + name)
        primary = record["target"] == "F"
        rows.append(
            dict(
                name=name,
                path=str(path),
                width=record["width"],
                target=record["target"],
                seed=record["seed"],
                budgets=list(BUDGETS if primary else SECONDARY),
            )
        )
    return rows


def eval_lane(lane):
    R.guard()
    R.bind()
    final = OUT / "evaluation" / (lane + ".npz")
    if final.exists():
        return dict(lane=lane, reused=True)
    arrays, sidecar = R.load_rows(lane, "test")
    with gzip.open(OUT / "reference" / (lane + ".json.gz"), "rt") as stream:
        reference = json.load(stream)["records"]
    if [r["id"] for r in reference] != [r["id"] for r in sidecar]:
        raise ValueError("reference rows are not aligned with the test rows")
    models = model_table(lane)
    m, b, n = len(models), len(BUDGETS), len(sidecar)
    shape = (m, b, n)
    out = dict(
        regret_typed=np.full(shape, np.nan),
        regret_class=np.full(shape, np.nan),
        cpu_ns=np.full(shape, -1, dtype=np.int64),
        iterations=np.full(shape, -1, dtype=np.int32),
        evaluations=np.full(shape, -1, dtype=np.int32),
        chosen=np.full(shape, -1, dtype=np.int64),
        agrees_reference=np.zeros(shape, dtype=bool),
        root_value=np.full(shape, np.nan),
        direct_regret_typed=np.full((m, n), np.nan),
        direct_agrees_reference=np.zeros((m, n), dtype=bool),
        bind_cpu_ns=np.full((m, n), -1, dtype=np.int64),
    )
    native = E.Native(OUT / "logs" / "eval" / (lane + ".jsonl"))
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    try:
        for index, row in enumerate(sidecar):
            proxy = reference[index]["proxy"]
            qhat = {entry["move_id"]: entry["qhat"] for entry in proxy["typed"]}
            best = reference[index]["chosen"]["move_id"]
            native.open(lane, row["history"], features=False)
            for offset in range(m):
                k = (index + offset) % m  # rotate model order across roots
                model = models[k]
                direct_done = False
                for j, budget in enumerate(BUDGETS):
                    if budget not in model["budgets"]:
                        continue
                    previous = native._binding["id"] if native._binding else None
                    result = native.fixed(
                        model["path"], budget, E.seed("eval", lane, row["id"], budget)
                    )
                    if native._binding["id"] != previous:
                        out["bind_cpu_ns"][k, index] = native._binding["receipt"][
                            "binding_process_cpu_ns"
                        ]
                    chosen = result["chosen"]
                    out["regret_typed"][k, j, index] = (
                        proxy["qstar"] - qhat[chosen["move_id"]]
                    )
                    out["regret_class"][k, j, index] = (
                        proxy["vstar"] - proxy["class_min"][str(chosen["policy_idx"])]
                    )
                    out["cpu_ns"][k, j, index] = result["cpu_used_at_stop_ns"]
                    out["iterations"][k, j, index] = result["iterations"]
                    out["evaluations"][k, j, index] = result["evaluator_calls"]
                    out["chosen"][k, j, index] = chosen["move_id"]
                    out["agrees_reference"][k, j, index] = chosen["move_id"] == best
                    out["root_value"][k, j, index] = result["root_value"]
                    if not direct_done:
                        policy = result["root_evaluation"]["policy"]
                        top = max(policy, key=lambda entry: entry["prob"])["move_id"]
                        out["direct_regret_typed"][k, index] = (
                            proxy["qstar"] - qhat[top]
                        )
                        out["direct_agrees_reference"][k, index] = top == best
                        direct_done = True
                native.forget()
    finally:
        life = native.close()
    final.parent.mkdir(parents=True, exist_ok=True)
    temporary = final.with_name("pending_" + final.name)
    np.savez_compressed(temporary, **out)
    temporary.rename(final)
    E.write(
        OUT / "evaluation" / (lane + ".json"),
        dict(
            schema="origin159_root_evaluation/v1",
            lane=lane,
            family=E.family(lane),
            plan_sha256=E.sha(R.PLAN),
            models=models,
            budgets=list(BUDGETS),
            roots=n,
            games=[r["game"] for r in sidecar],
            npz_sha256=E.sha(final),
            native_process=life,
            producer_sha256=E.sha(__file__),
            allin_cpu_ns=time.process_time_ns() - cpu0 + life["cpu_ns"],
            wall_ns=time.perf_counter_ns() - wall0,
            regret_rule="typed: qstar - qhat(chosen); class: vstar - class_min; unvisited reference actions imputed by reference root value",
            cpu_note="cpu_used_at_stop_ns of each search under concurrent lane workers; model order rotated per root",
        ),
    )
    print("EVAL159", lane, m, n, flush=True)
    return dict(lane=lane, models=m, roots=n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--lane", action="append")
    args = parser.parse_args()
    selected = args.lane or E.lanes()
    order = sorted(
        selected, key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1)
    )
    value, cost = E.invocation_cost(lambda: R.run_jobs(eval_lane, order, args.workers))
    E.write(
        E.RUN / "cost159" / f"eval-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin159_command_cost/v1",
            command="eval",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND159 eval", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
