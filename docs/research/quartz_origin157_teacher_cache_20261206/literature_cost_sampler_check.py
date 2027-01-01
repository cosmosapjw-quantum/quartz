"""Independent finite checks of a cost-aware teacher/gradient sampler.

This validates the finite algebraic allocation, not game strength or SGD convergence.
Run: python3 literature_cost_sampler_check.py
"""

import json
import math
import random
from pathlib import Path


def optimal_p(a, b, c):
    if not any(a):
        return [1 / len(a)] * len(a)

    def ps(k):
        return [math.sqrt(x / (k * cost + b)) if x else 0.0 for x, cost in zip(a, c)]

    if b > 0 and abs(sum(ps(0)) - 1) < 1e-13:
        return ps(0)
    lo, hi = 0.0, 1.0
    while sum(ps(hi)) > 1:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        if sum(ps(mid)) > 1:
            lo = mid
        else:
            hi = mid
    return ps((lo + hi) / 2)


def objective(p, a, b, c):
    return sum(x * y for x, y in zip(p, c)) * (sum(x / y for x, y in zip(a, p)) - b)


def main():
    rng = random.Random(15720261206)
    witnesses = []
    for case in range(24):
        g = [[rng.uniform(-2, 2) for _ in range(4)] for _ in range(3)]
        w0 = [rng.uniform(0.2, 2) for _ in range(3)]
        w = [x / sum(w0) for x in w0]
        c = [10 ** rng.uniform(-1, 2) for _ in range(3)]
        mu = [sum(wi * gi[j] for wi, gi in zip(w, g)) for j in range(4)]
        a = [wi * wi * sum(v * v for v in gi) for wi, gi in zip(w, g)]
        b = sum(v * v for v in mu)
        p = optimal_p(a, b, c)
        value = objective(p, a, b, c)
        candidates = [
            [i / 160, j / 160, (160 - i - j) / 160]
            for i in range(1, 159)
            for j in range(1, 160 - i)
        ]
        grid = min(objective(pp, a, b, c) for pp in candidates)
        unbiased = [
            sum(pi * (wi / pi) * gi[j] for pi, wi, gi in zip(p, w, g)) for j in range(4)
        ]
        kkt = [(ai / pi**2 - b) / ci for ai, pi, ci in zip(a, p, c)]
        witnesses.append(
            {
                "case": case,
                "p": p,
                "cost": c,
                "weights": w,
                "optimal_objective": value,
                "grid_min": grid,
                "uniform_objective": objective([1 / 3] * 3, a, b, c),
                "normalization_error": abs(sum(p) - 1),
                "unbiased_error": max(abs(x - y) for x, y in zip(mu, unbiased)),
                "kkt_spread": max(kkt) - min(kkt),
                "grid_ge_optimal": grid + 1e-10 >= value,
            }
        )
    out = {
        "status": "numerically_checked",
        "seed": 15720261206,
        "cases": len(witnesses),
        "simplex_grid_points_per_case": 12561,
        "all_grid_ge_optimal": all(x["grid_ge_optimal"] for x in witnesses),
        "max_normalization_error": max(x["normalization_error"] for x in witnesses),
        "max_unbiased_error": max(x["unbiased_error"] for x in witnesses),
        "max_kkt_spread": max(x["kkt_spread"] for x in witnesses),
        "scope": "24 finite fixed-gradient three-component problems; no game or network training claim",
        "witnesses": witnesses,
    }
    assert out["all_grid_ge_optimal"]
    assert out["max_normalization_error"] < 1e-12
    assert out["max_unbiased_error"] < 1e-12
    Path(__file__).with_name("literature_cost_sampler_results.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    print(json.dumps({k: v for k, v in out.items() if k != "witnesses"}, indent=2))


if __name__ == "__main__":
    main()
