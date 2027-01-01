#!/usr/bin/env python3
"""Prototype: cost-aware stratified allocation for a fixed equal-family objective.

This computes sample allocations; it does not modify the153 controller or train
an additional model. Variances must describe the declared within-family sampler.
"""

import json, math
from fractions import Fraction as F
from pathlib import Path


def continuous_allocation(weights, sigmas, costs, budget, floors=None):
    weights, sigmas, costs = map(list, (weights, sigmas, costs))
    n = len(weights)
    floors = [1.0] * n if floors is None else list(floors)
    assert n > 0 and len(sigmas) == len(costs) == len(floors) == n
    assert all(math.isfinite(x) for v in (weights, sigmas, costs, floors) for x in v)
    assert all(x >= 0 for x in weights + sigmas + floors) and all(x > 0 for x in costs)
    assert math.isclose(sum(weights), 1.0, abs_tol=1e-12)
    assert math.isfinite(budget) and budget >= sum(c * f for c, f in zip(costs, floors))
    if not any(w * s > 0 for w, s in zip(weights, sigmas)):
        return floors
    assert budget > 0, "positive-variance sampling needs positive budget"
    minimum = sum(c * f for c, f in zip(costs, floors))
    if budget == minimum:
        return floors

    def at(lam):
        return [
            max(m, w * s / math.sqrt(lam * c))
            for w, s, c, m in zip(weights, sigmas, costs, floors)
        ]

    lo, hi = 0.0, 1.0
    while sum(c * x for c, x in zip(costs, at(hi))) > budget:
        hi *= 2
    for _ in range(160):
        mid = (lo + hi) / 2
        if sum(c * x for c, x in zip(costs, at(mid))) > budget:
            lo = mid
        else:
            hi = mid
    answer = at(hi)
    assert sum(c * x for c, x in zip(costs, answer)) <= budget * (1 + 1e-12)
    return answer


def verify():
    # Conditional independent draws within two finite strata; vector-gradient
    # variance is the trace of covariance. CPU costs are fixed per draw.
    w = [0.5, 0.5]
    s = [1.0, 4.0]
    c = [1.0, 4.0]
    b = 90.0
    n = continuous_allocation(w, s, c, b, [1.0, 1.0])
    assert all(abs(x - y) < 1e-10 for x, y in zip(n, [10.0, 20.0]))
    objective = lambda a, b: F(1, 4) / a + F(4) / b
    trials = []
    for a in range(1, 90):
        for k in range(1, 23):
            if a + 4 * k <= 90:
                trials.append((objective(a, k), a, k))
    best = min(trials)
    assert best == (F(9, 40), 10, 20)
    equal = objective(18, 18)
    assert equal == F(17, 72)
    # A binding coverage floor exercises the KKT max(floor, unconstrained) branch.
    constrained = continuous_allocation(w, s, c, b, [30.0, 1.0])
    assert all(abs(x - y) < 1e-10 for x, y in zip(constrained, [30.0, 15.0]))
    assert continuous_allocation(w, [0.0, 0.0], c, 90.0, [2.0, 3.0]) == [2.0, 3.0]
    return {
        "schema": "origin153_stratified_gradient_allocation_prototype/v1",
        "status": "numerically_checked_conditional_prototype",
        "conditions": [
            "fixed common-parameter objective sum_f w_f E_f[g]",
            "independent within-family sampling conditional on the fixed corpus",
            "known trace variances sigma_f^2 and constant positive per-draw CPU costs",
            "continuous n_f; integer deployment needs a separate allocation rule",
        ],
        "formula": "min sum_f w_f^2 sigma_f^2/n_f subject to sum_f c_f n_f<=B; n_f=max(m_f,w_f sigma_f/sqrt(lambda*c_f))",
        "unconstrained_optimum": "(sum_f w_f sigma_f sqrt(c_f))^2/B",
        "example": {
            "weights": w,
            "sigmas": s,
            "costs": c,
            "budget": b,
            "allocation": n,
            "exact_integer_grid_cases": len(trials),
            "exact_integer_optimum": [10, 20],
            "variance_optimum": str(best[0]),
            "equal_sample_allocation": [18, 18],
            "equal_sample_variance": str(equal),
            "variance_reduction_fraction": str(1 - best[0] / equal),
            "binding_floor_allocation": constrained,
        },
        "limits": [
            "prototype not integrated into153native ortraining drivers",
            "cost of estimating variances and adapting allocations must be charged",
            "older correlated game evidence is not converted into independent samples",
            "unknown or nonstationary variance removes the numerical optimality claim",
            "common gradient parameter space required; separate existing per-lane153networks are not silently pooled",
        ],
    }


if __name__ == "__main__":
    out = verify()
    p = Path(__file__).resolve().parent / "C09_STRATIFIED153.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))
