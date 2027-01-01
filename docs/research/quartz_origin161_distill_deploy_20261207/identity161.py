#!/usr/bin/env python3
"""C02 identity panel: Origin160 executable (package V) versus the Origin161 executable under each switch.

Per lane: the first 16 Origin159 test roots, logical budgets N in {32, 128}, models {frozen hidden-32,
width-8 Origin159 student (target F, seed 1595101)}, identical search seeds. Arms: b160_default and
b160_V (mcts_demo160, published), b161_default, b161_V, b161_robust (V + QUARTZ161_DEADLINE=robust),
b161_resident (V + QUARTZ161_RESIDENT=1) and b161_V2 (QUARTZ161_V2=1). Recorded per query: chosen move,
root action visits and Q (exact JSON doubles), root value, iterations, evaluator calls, CPU at stop, clock
reads and the origin160/origin161 receipt blocks.
Width extension: generated width-64 and width-128 models (deterministic random weights, QZ139MLP) run on
the b161 arms only; the root prior returned by the native search equals the float64 forward of the same
weights (checked in check_C02.py).
"""

import argparse
import gzip
import json
import struct
import sys
import time

import numpy as np

import engine161 as E

OUT = E.RUN / "identity161"
ROOTS = 16
BUDGETS = (32, 128)
ARMS = {
    "b160_default": (E.BINARY160, E.BINARY160_SHA, {}),
    "b160_V": (E.BINARY160, E.BINARY160_SHA, {"QUARTZ160_V": "1"}),
    "b161_default": (E.BINARY161, None, {}),
    "b161_V": (E.BINARY161, None, {"QUARTZ160_V": "1"}),
    "b161_robust": (
        E.BINARY161,
        None,
        {"QUARTZ160_V": "1", "QUARTZ161_DEADLINE": "robust"},
    ),
    "b161_resident": (
        E.BINARY161,
        None,
        {"QUARTZ160_V": "1", "QUARTZ161_RESIDENT": "1"},
    ),
    "b161_V2": (E.BINARY161, None, {"QUARTZ161_V2": "1"}),
}
WIDE = (64, 128)


def wide_model(lane, h):
    """Deterministic width-h model with the Origin160 initialisation bounds (generator per lane and width)."""
    path = OUT / "models" / lane / f"w{h}_identity161.bin"
    if path.exists():
        return str(path)
    actions = E.model_identity(E.frozen_model(lane))["n_actions"]
    rng = np.random.default_rng(E.seed("identity161-wide", lane, h) % (2**63))
    parts = [
        rng.uniform(-1, 1, (h, 256)) / 16.0,
        rng.uniform(-1, 1, h) / 16.0,
        rng.uniform(-1, 1, (actions, h)) / np.sqrt(h),
        rng.uniform(-1, 1, actions) / np.sqrt(h),
        rng.uniform(-1, 1, h) / np.sqrt(h),
        rng.uniform(-1, 1, 1) / np.sqrt(h),
    ]
    raw = (
        b"QZ139MLP"
        + struct.pack("<III", 256, h, actions)
        + b"".join(p.astype("<f4").tobytes() for p in parts)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return str(path)


def models(lane, arm):
    out = {
        "frozen32": str(E.frozen_model(lane)),
        "w8_F_s1595101": str(E.OUT159 / "models" / lane / "w8_F_s1595101.bin"),
    }
    if arm.startswith("b161"):
        out.update({f"w{h}_identity161": wide_model(lane, h) for h in WIDE})
    return out


def roots(lane):
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as stream:
        return json.load(stream)[:ROOTS]


def lane_panel(lane):
    final = OUT / f"{lane}.json"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    rows = roots(lane)
    result = dict(
        schema="origin161_identity_panel/v1",
        lane=lane,
        arms={},
        binary161_sha256=E.sha(E.BINARY161),
        binary160_sha256=E.BINARY160_SHA,
    )
    cpu0 = time.process_time_ns()
    lives = {}
    for arm, (binary, digest, env) in ARMS.items():
        E.bind_binary(binary, digest, kernel="transposed", extra_env=env)
        native = E.Native(OUT / "logs" / f"{lane}_{arm}.jsonl")
        records = []
        try:
            for row in rows:
                for name, model in models(lane, arm).items():
                    for budget in BUDGETS:
                        state = native.open(
                            lane, row["history"], features=name.endswith("identity161")
                        )
                        r = native.fixed(
                            model,
                            budget,
                            E.seed("identity161", lane, row["id"], name, budget),
                            scores=True,
                        )
                        rec = dict(
                            root=row["id"],
                            model=name,
                            budget=budget,
                            chosen=r["chosen"]["move_id"],
                            visits=[s["visits"] for s in r["root_action_scores"]],
                            q=[s["q"] for s in r["root_action_scores"]],
                            root_value=r["root_value"],
                            iterations=r["iterations"],
                            evaluator_calls=r["evaluator_calls"],
                            cpu_ns=r["cpu_used_at_stop_ns"],
                            clock_reads=r.get("cpu_clock_reads"),
                            poll_mode=r.get("cpu_poll_mode"),
                            origin160=r["memory"].get("origin160"),
                            origin161=r["memory"].get("origin161"),
                        )
                        if name.endswith("identity161") and budget == BUDGETS[0]:
                            rec.update(
                                x256=state["x256"],
                                legal=[m["policy_idx"] for m in state["legal"]],
                                root_prior=[
                                    [e["move_id"], e["prob"]]
                                    for e in r["root_evaluation"]["policy"]
                                ],
                                root_nn_value=r["root_evaluation"]["value"],
                                legal_moves=[m["move_id"] for m in state["legal"]],
                            )
                        records.append(rec)
                        native.forget()
        finally:
            lives[arm] = native.close()
        result["arms"][arm] = records
    result["native_processes"] = lives
    result["allin_cpu_ns"] = (
        time.process_time_ns() - cpu0 + sum(v["cpu_ns"] for v in lives.values())
    )
    E.write(final, result)
    print("IDENTITY161", lane, flush=True)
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
            return list(pool.map(lane_panel, order))

    value, cost = E.invocation_cost(run)
    E.write(
        E.RUN / "cost161" / f"identity-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin161_command_cost/v1",
            command="identity",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND161 identity", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
