#!/usr/bin/env python3
"""Value-identity check of the Origin159 evaluator kernel against the inherited arithmetic.

For every lane and calibration root the same fixed-iteration query is answered by
(a) the unchanged Origin157 executable, (b) the Origin159 executable with the
reference kernel and (c) the Origin159 executable with the transposed kernel.
The decision-relevant payload must be equal as numbers (JSON float equality, so a
sign-of-zero difference counts as equal and is counted separately).
"""

import json
import math
import sys

import engine159 as E

BUDGETS = (1, 32, 256)


def payload(result):
    keep = {}
    for key in (
        "chosen",
        "policy",
        "root_value",
        "root_evaluation",
        "iterations",
        "evaluator_calls",
        "root_visits",
        "root_action_scores",
        "stop_reason",
        "value_target_type",
        "fallback_type",
    ):
        keep[key] = result.get(key)
    return keep


def signed_zero_count(value):
    if isinstance(value, float):
        return int(value == 0.0 and math.copysign(1.0, value) < 0)
    if isinstance(value, dict):
        return sum(signed_zero_count(v) for v in value.values())
    if isinstance(value, list):
        return sum(signed_zero_count(v) for v in value)
    return 0


def run(configuration, lane, roots, model, splits_seed):
    binary, digest, kernel = configuration
    E.bind_binary(binary, digest, kernel=kernel)
    native = E.Native(
        E.RUN
        / "pending_kernel_check159"
        / "logs"
        / f"{lane}-{kernel or 'bin'}-{binary.name}.jsonl"
    )
    out = []
    try:
        for root in roots:
            native.open(lane, root["history"], root["initial_options"], features=True)
            for n in BUDGETS:
                r = native.fixed(
                    model, n, E.seed("kernel-check", lane, root["id"], n), scores=True
                )
                out.append(payload(r))
    finally:
        life = native.close()
    if life["exit_code"] != 0:
        raise ValueError("native exit failure")
    return out


def main():
    panel = E.read(E.RUN158 / "learning158/PANEL158.json")
    configurations = {
        "binary157": (E.BINARY157, E.BINARY157_SHA, None),
        "reference159": (E.BINARY159, None, "reference"),
        "transposed159": (E.BINARY159, None, "transposed"),
    }
    summary = {}
    for lane in E.lanes():
        roots = (
            panel["lanes"][lane]["splits"]["calibration"]
            + panel["lanes"][lane]["splits"]["test"]
        )
        model = E.frozen_model(lane)
        results = {
            name: run(cfg, lane, roots, model, 0)
            for name, cfg in configurations.items()
        }
        base = results["binary157"]
        row = dict(queries=len(base), budgets=list(BUDGETS))
        for name in ("reference159", "transposed159"):
            equal = sum(a == b for a, b in zip(base, results[name]))
            text_equal = sum(
                json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
                for a, b in zip(base, results[name])
            )
            row[name] = dict(
                numerically_equal=equal,
                textually_equal=text_equal,
                negative_zero_fields=sum(signed_zero_count(x) for x in results[name]),
            )
        row["negative_zero_fields_binary157"] = sum(signed_zero_count(x) for x in base)
        summary[lane] = row
        print("KERNEL159", lane, json.dumps(row, sort_keys=True), flush=True)
    total = sum(v["queries"] for v in summary.values())
    value = dict(
        schema="origin159_kernel_identity/v1",
        binary157=E.BINARY157_SHA,
        binary159=E.sha(E.BINARY159),
        lanes=summary,
        total_queries=total,
        all_reference_equal=all(
            v["reference159"]["numerically_equal"] == v["queries"]
            for v in summary.values()
        ),
        all_transposed_equal=all(
            v["transposed159"]["numerically_equal"] == v["queries"]
            for v in summary.values()
        ),
        comparison="JSON numeric equality of chosen move, visit policy, root value, root evaluation and root action scores",
    )
    E.write(E.RUN / "pending_kernel_check159" / "KERNEL_IDENTITY159.json", value)
    (E.RUN / "pending_kernel_check159").rename(E.RUN / "kernel_check159")
    print(
        "KERNEL159_DONE",
        total,
        value["all_reference_equal"],
        value["all_transposed_equal"],
        flush=True,
    )


if __name__ == "__main__":
    main()
