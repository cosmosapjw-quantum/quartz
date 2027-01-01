#!/usr/bin/env python3
"""Exact finite-grid proposal controls, independent of production Rust."""

from fractions import Fraction as F
from pathlib import Path
import hashlib
import json


def ceil_fraction(x):
    return (x.numerator + x.denominator - 1) // x.denominator


def digital_counts(q, S, epsilon=F(1, 5)):
    n = len(q)
    assert n > 0 and sum(q) == 1 and min(q) >= 0
    floor = ceil_fraction(S * epsilon / n)
    if n * floor > S:
        raise ValueError("grid cannot realize the declared support floor")
    raw = [S * x for x in q]
    counts = [max(floor, x.numerator // x.denominator) for x in raw]
    delta = S - sum(counts)
    if delta >= 0:
        order = sorted(range(n), key=lambda i: (-(raw[i] - int(raw[i])), i))
        for t in range(delta):
            counts[order[t % n]] += 1
    else:
        for _ in range(-delta):
            candidates = [i for i in range(n) if counts[i] > floor]
            i = min(candidates, key=lambda j: (-(counts[j] - floor), j))
            counts[i] -= 1
    return counts


def main():
    cases = 0
    for n in range(1, 8):
        for power in range(3, 8):
            S = 2**power
            for shift in range(5):
                a = [F(1 + (i + shift) % 7) for i in range(n)]
                q = [F(1, 5 * n) + F(4, 5) * x / sum(a) for x in a]
                k = digital_counts(q, S)
                qd = [F(x, S) for x in k]
                assert sum(k) == S and min(qd) >= F(1, 5 * n)
                assert sum(abs(x - y) for x, y in zip(q, qd)) < F(2 * n, S)
                gradients = [F((-1) ** i * (i + 1), 7) for i in range(n)]
                mu = sum(gradients) / n
                boundaries = []
                acc = 0
                for count in k:
                    acc += count
                    boundaries.append(acc)
                enum_mean = F(0)
                for j in range(S):
                    i = next(i for i, b in enumerate(boundaries) if j < b)
                    enum_mean += gradients[i] / (n * qd[i] * S)
                assert enum_mean == mu
                cases += 1
    q = [F(2, 5), F(2, 5), F(1, 5)]
    k = digital_counts(q, 16)
    g = [F(1), F(-2), F(4)]
    qd = [F(x, 16) for x in k]
    actual = sum(qd[i] * g[i] / (3 * qd[i]) for i in range(3))
    nominal = sum(qd[i] * g[i] / (3 * q[i]) for i in range(3))
    assert k == [7, 6, 3] and actual == 1 and nominal == F(95, 96)
    try:
        digital_counts([F(1, 3)] * 3, 2, F(1))
    except ValueError:
        infeasible = True
    else:
        raise AssertionError("infeasible floor was not rejected")
    outside = digital_counts([F(1), F(0)], 128)
    outside_l1 = sum(abs(F(x, 128) - y) for x, y in zip(outside, [F(1), F(0)]))
    assert outside == [115, 13] and outside_l1 == F(13, 64) and outside_l1 > F(1, 32)
    path = Path(__file__)
    out = {
        "schema": "origin158_C01_digital_proposal_check/v1",
        "status": "passed",
        "arithmetic": "exact fractions.Fraction",
        "scope": "finite implementation prototype, no training or strength credit",
        "rational_cases": cases,
        "full_grid_enumeration": True,
        "counts_example": k,
        "actual_denominator_mean": str(actual),
        "nominal_denominator_mean": str(nominal),
        "nominal_bias": str(nominal - 1),
        "infeasible_floor_rejected": infeasible,
        "floor_premise_counterexample": {
            "counts": outside,
            "l1": str(outside_l1),
            "inapplicable_bound": "1/32",
        },
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    path.with_name("C01_CHECK.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
