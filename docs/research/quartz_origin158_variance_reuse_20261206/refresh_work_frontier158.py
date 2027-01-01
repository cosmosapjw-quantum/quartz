#!/usr/bin/env python3
"""Executable exact work constraint for the next snapshot-refresh mutation.

This reads completed Origin158 evidence, not new training observations. Its
budget is legal-policy row forwards, not wall time, full-network evaluations,
or original Quartz P2. Variance acceptance remains a separate obligation.
"""

from pathlib import Path
import argparse
import hashlib
import json
import math
import statistics


def refresh_cap(steps, population, baseline_batch=4, selected_batch=1):
    for value in (steps, population, baseline_batch, selected_batch):
        if type(value) is not int or value <= 0:
            raise ValueError("work geometry must contain positive integers")
    if population <= selected_batch:
        raise ValueError("this snapshot model requires population > selected batch")
    # fused refresh costs n; each of the other T-R steps costs selected_batch.
    numerator = (baseline_batch - selected_batch) * steps - 1
    return max(0, min(steps, numerator // (population - selected_batch)))


def fixed_cadence_window(
    steps, population, maximum_age, baseline_batch=4, selected_batch=1
):
    if type(maximum_age) is not int or maximum_age <= 0:
        raise ValueError("maximum age must be a positive integer")
    cap = refresh_cap(steps, population, baseline_batch, selected_batch)
    if not cap:
        return None
    first = (steps + cap - 1) // cap
    return (first, maximum_age) if first <= maximum_age else None


def check():
    cases = 0
    for population in (2, 3, 4, 8, 16, 32, 64):
        for steps in range(1, 201):
            for baseline in (1, 2, 4, 8):
                valid = [
                    r
                    for r in range(1, steps + 1)
                    if population * r + (steps - r) < baseline * steps
                ]
                cap = refresh_cap(steps, population, baseline)
                if cap != (max(valid) if valid else 0):
                    raise AssertionError(
                        "closed refresh cap differs from exhaustive operation count"
                    )
                window = fixed_cadence_window(steps, population, 32, baseline)
                ages = [
                    age
                    for age in range(1, 33)
                    if population * math.ceil(steps / age)
                    + (steps - math.ceil(steps / age))
                    < baseline * steps
                ]
                if ages != (list(range(window[0], window[1] + 1)) if window else []):
                    raise AssertionError(
                        "integer cadence interval differs from exhaustive schedule"
                    )
                cases += 1
    assert refresh_cap(96, 32) == 9
    assert fixed_cadence_window(96, 32, 32) == (11, 32)
    return dict(
        status="finite_integer_controls_passed",
        cases=cases,
        fixed96_refresh_cap=9,
        fixed96_work_cadence_interval=[11, 32],
    )


def analyze(directory):
    directory = Path(directory)
    source = directory / "HEAD_ANALYSIS158.json"
    payload = source.read_bytes()
    analysis = json.loads(payload)
    controls = check()
    rows = [
        x
        for x in analysis["observations"]
        if x["cell"]["mode"] == "fixed"
        and x["cell"]["window"] == 0
        and x["cell"]["arm"] == "cv_adaptive1"
    ]
    assert len(rows) == 69 and len({x["cell"]["input_key"] for x in rows}) == 69
    records = []
    for row in rows:
        n, t, r = (row["native"][key] for key in ("n", "updates", "refreshes"))
        expected = n * r + t - r
        assert row["native"]["forwards"] == expected
        cap = refresh_cap(t, n)
        records.append(
            dict(
                input_key=row["cell"]["input_key"],
                updates=t,
                population=n,
                actual_refreshes=r,
                maximum_strictly_cheaper_refreshes=cap,
                actual_head_forwards=expected,
                baseline_head_forwards=4 * t,
                has_strict_head_forward_saving=expected < 4 * t,
                minimum_work_feasible_cadence=fixed_cadence_window(t, n, 32),
                source_receipt=row["receipt"],
            )
        )
    result = dict(
        schema="origin158_exact_refresh_work_frontier/v1",
        controls=controls,
        source=dict(
            path=str(source),
            sha256=hashlib.sha256(payload).hexdigest(),
            bytes=len(payload),
        ),
        producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        independent_learning_trajectories_claim=False,
        unique_input_trajectories=len(rows),
        without_head_forward_saving=sum(
            not r["has_strict_head_forward_saving"] for r in records
        ),
        refresh_range=[
            min(r["actual_refreshes"] for r in records),
            max(r["actual_refreshes"] for r in records),
        ],
        mean_refreshes=statistics.mean(r["actual_refreshes"] for r in records),
        records=records,
        proof="C=nR+m(T-R); strict C<bT iff R<=floor(((b-m)T-1)/(n-m)), with 1<=R<=T and n>m",
        next_consumer="intersect this exact work constraint with the independently declared variance/step-size condition before a new refresh policy is released",
        limitations="forward count alone is not a CPU certificate; no guarantee of variance feasibility or loss/root improvement; original P2 unchanged",
        new_training_runs=0,
        new_empirical_reward=0,
    )
    (directory / "REFRESH_WORK_FRONTIER158.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "schema",
                    "unique_input_trajectories",
                    "without_head_forward_saving",
                    "refresh_range",
                    "mean_refreshes",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--directory", type=Path, default=Path(__file__).resolve().parent
    )
    args = parser.parse_args()
    if args.check:
        print(json.dumps(check(), sort_keys=True))
    else:
        analyze(args.directory)
