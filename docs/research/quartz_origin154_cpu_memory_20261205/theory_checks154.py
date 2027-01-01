#!/usr/bin/env python3
"""Bounded mathematical checks for154; never starts game/model experiments.

Run: python theory_checks154.py
Exact finite enumeration checks specific assertions, not general theorem proof.
"""

from __future__ import annotations
from pathlib import Path
from fractions import Fraction
import datetime
import hashlib
import itertools
import json
import math
import platform
import random
import sys
import time

HERE = Path(__file__).resolve().parent
SEED = 1540601


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clock_checks():
    boundary_cases = 0
    reserve_cases = 0
    max_observed_overrun = 0
    for budget, initial, tail in itertools.product(range(1, 13), range(6), range(3)):
        for increments in itertools.product((1, 2, 5), repeat=5):
            c = initial
            started = []
            for step in increments:
                if c >= budget:
                    break
                started.append(step)
                c += step
            total = c + tail
            quantum = max(started, default=0)
            assert total <= max(budget, initial) + quantum + tail
            max_observed_overrun = max(max_observed_overrun, total - budget)
            boundary_cases += 1
            # Strict reservation claim only when mandatory initialization is feasible.
            if initial + tail <= budget:
                c = initial
                bound = max(increments)
                for step in increments:
                    if c + bound + tail > budget:
                        break
                    c += step
                assert c + tail <= budget
                reserve_cases += 1
    # An empirical/underestimated reserve is not a deterministic bound.
    budget, initial, forecast, actual, tail = 5, 0, 2, 7, 1
    assert initial + forecast + tail <= budget
    assert initial + actual + tail > budget
    return {
        "boundary_cases": boundary_cases,
        "strict_reserve_feasible_cases": reserve_cases,
        "max_observed_overrun_integer_time_units": max_observed_overrun,
        "underestimated_reserve_counterexample": {
            "budget": budget,
            "reserve": forecast,
            "actual_quantum": actual,
            "tail": tail,
            "total": initial + actual + tail,
        },
    }


def alias_hinge(q, mapping, logits):
    classes = sorted(set(mapping))
    lower = {i: min(v for v, j in zip(q, mapping) if j == i) for i in classes}
    vmax = max(lower.values())
    qmax = max(q)
    best = [i for i in classes if lower[i] == vmax]
    zbest = max(logits[i] for i in best)
    excess = max(vmax - lower[i] + logits[i] - zbest for i in classes)
    floor = qmax - vmax
    return lower, excess, floor


def hinge_checks():
    exact = 0
    floors_positive = 0
    # Every surjection from four typed actions to1,2,3 classes, plus identity.
    maps = []
    for k in (1, 2, 3):
        maps.extend(
            m for m in itertools.product(range(k), repeat=4) if len(set(m)) == k
        )
    maps.append((0, 1, 2, 3))
    for mapping in maps:
        k = max(mapping) + 1
        for q in itertools.product((-1, 0, 1), repeat=4):
            for z in itertools.product((-2, 0, 2), repeat=k):
                v, h, floor = alias_hinge(q, mapping, z)
                assert h >= 0 and floor >= 0
                for i in range(k):
                    if z[i] == max(z):
                        for a, j in enumerate(mapping):
                            if j == i:
                                assert max(q) - q[a] <= floor + h
                optimum = tuple(v[i] - max(v.values()) for i in range(k))
                _, zero, minimum = alias_hinge(q, mapping, optimum)
                assert zero == 0 and minimum == floor
                exact += 1
                floors_positive += floor > 0
    rng = random.Random(SEED)
    perturbed = 0
    for _ in range(10000):
        k = rng.randint(1, 5)
        mapping = tuple(range(k)) + tuple(
            rng.randrange(k) for _ in range(rng.randint(0, 4))
        )
        truth = tuple(Fraction(rng.randint(-16, 16), 16) for _ in mapping)
        errors = tuple(Fraction(rng.randint(-4, 4), 16) for _ in mapping)
        q = tuple(a + b for a, b in zip(truth, errors))
        z = tuple(Fraction(rng.randint(-16, 16), 8) for _ in range(k))
        _, h, floor = alias_hinge(q, mapping, z)
        epsilon = max(abs(e) for e in errors)
        for i in range(k):
            if z[i] == max(z):
                for a, j in enumerate(mapping):
                    if j == i:
                        assert max(truth) - truth[a] <= floor + h + 2 * epsilon
        perturbed += 1
    return {
        "exact_integer_cases": exact,
        "class_maps": len(maps),
        "cases_with_positive_alias_floor": floors_positive,
        "random_rational_teacher_error_cases": perturbed,
        "all_argmax_ties_and_all_typed_members_checked": True,
    }


def routing_checks():
    cases = 0
    for mean, forecast in itertools.product(range(-20, 21), repeat=2):
        oracle = int(mean > 0)
        route = int(forecast > 0)
        regret = mean * (oracle - route)
        assert 0 <= regret <= abs(mean - forecast)
        cases += 1
    tax_net = Fraction(1, 10) * 10 - 2
    assert tax_net == -1
    return {
        "sign_regret_integer_cases": cases,
        "always_paid_gate_tax_counterexample_microseconds": float(tax_net),
        "counterexample": "10% of queries save10us; every query pays2us; population net=-1us/query",
    }


def prefix_counterexample():
    # Identical logical recommendations; deterministic values of the returned choices.
    recommendations = ["good", "bad"]
    utility = {"good": 1, "bad": 0}
    costs = {"fresh": [2, 2], "lazy": [1, 1]}
    budget = 2
    counts = {}
    for arm, steps in costs.items():
        elapsed = 0
        n = 0
        for duration in steps:
            if elapsed >= budget:
                break
            elapsed += duration
            n += 1
        counts[arm] = n
    assert counts == {"fresh": 1, "lazy": 2}
    assert (
        utility[recommendations[counts["fresh"] - 1]]
        > utility[recommendations[counts["lazy"] - 1]]
    )
    return {
        "logical_recommendations": recommendations,
        "costs": costs,
        "budget": budget,
        "completed_counts": counts,
        "fixed_prefix_equal": True,
        "meaning": "A prefix-coupling assumption alone cannot imply utility monotonicity under a CPU stop.",
    }


def main():
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t = time.perf_counter()
    inputs = [
        Path(__file__).resolve(),
        HERE / "NOVELTY154_THEORY.json",
        HERE / "WOLFRAM154.json",
    ]
    before = {str(p): digest(p) for p in inputs}
    result = {
        "schema": "origin154_theory_finite_checks/v1",
        "status": "pass_scoped",
        "seed": SEED,
        "code_sha256": before[str(Path(__file__).resolve())],
        "assertion_tested": "Finite boundary/strict-reserve budgets, alias-aware hinge regret/floor, sign-gate error and CPU-stop prefix counterexamples.",
        "clock": clock_checks(),
        "alias_hinge": hinge_checks(),
        "routing": routing_checks(),
        "prefix_counterexample": prefix_counterexample(),
        "limits": [
            "Finite checks support the accompanying proofs; they are not native implementation verification.",
            "No cost distribution, conditional coverage, teacher accuracy or playing advantage is inferred.",
            "Rational perturbations test given finite error bounds, not actual finite-search calibration.",
        ],
    }
    after = {str(p): digest(p) for p in inputs}
    assert before == after
    result["runtime_seconds"] = time.perf_counter() - t
    out = HERE / "THEORY_CHECKS154.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    manifest = {
        "schema_version": 2,
        "claim_id": "154-P1-P5-finite",
        "repository": {
            "commit": "e32108111b7ae665b57efe041fb937d45e7a0d47",
            "dirty": True,
        },
        "command": [sys.executable, str(Path(__file__).resolve())],
        "environment": {
            "software": [{"name": "Python", "version": platform.python_version()}],
            "hardware": platform.machine(),
        },
        "mathematics": {
            "assertion_tested": result["assertion_tested"],
            "coefficient_domain": "integers and exact rationals",
            "conventions": "Costs use CPU-time units; class map is many-to-one; root utility is dimensionless.",
            "inputs": [],
            "bounds": {
                "clock_budget": [1, 12],
                "initial_cost": [0, 5],
                "tail_cost": [0, 2],
                "cost_sequences": "{1,2,5}^5",
                "exact_typed_actions": 4,
                "exact_classes": "1,2,3 plus identity4",
                "reference_scores": "{-1,0,1}^4",
                "logits": "{-2,0,2}^class_count",
            },
            "non_claims": result["limits"],
        },
        "randomness": {
            "used": True,
            "generator": "Python random.Random (MT19937)",
            "seed": SEED,
        },
        "run": {
            "started_at": started,
            "runtime_seconds": result["runtime_seconds"],
            "exit_status": 0,
            "status": "completed",
            "resource_limits": {
                "memory_bytes": None,
                "cpu_seconds": None,
                "max_cores": 1,
                "max_threads": 1,
            },
        },
        "outputs": [{"path": out.name, "sha256": digest(out), "kind": "result"}],
        "checks": [
            {"name": k, "result": "pass_scoped"}
            for k in ("clock", "alias_hinge", "routing", "prefix_counterexample")
        ],
        "result": "implementation and finite assertion verified in the stated range",
        "residual_risks": result["limits"],
        "input_artifacts": [
            {"path": p.name, "sha256": before[str(p)], "sha256_after": after[str(p)]}
            for p in inputs
        ],
        "declared_results": [{"path": out.name, "kind": "result"}],
    }
    (HERE / "THEORY_CHECKS154_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "runtime_seconds": result["runtime_seconds"],
                "clock": result["clock"],
                "alias_hinge": result["alias_hinge"],
                "result_sha256": digest(out),
                "code_sha256": result["code_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
