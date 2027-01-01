"""Finite witnesses for Origin156 theory; no fitting, native or game execution.

The general claims are proved in THEORY156.md. These checks compare distinct
computational forms and test edge cases; randomized checks have finite scope.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import sympy as sp

SEED = 1560507


def ce(z, target, legal, sentinel=-7.0):
    masked = np.where(legal, z, sentinel)
    top = masked.max(axis=1, keepdims=True)
    logsum = np.log(np.exp(masked - top).sum(axis=1)) + top[:, 0]
    return float(np.mean(target.sum(axis=1) * logsum - (target * masked).sum(axis=1)))


def head_residual(z, target, legal, sentinel=-7.0):
    masked = np.where(legal, z, sentinel)
    e = np.exp(masked - masked.max(axis=1, keepdims=True))
    prob = e / e.sum(axis=1, keepdims=True)
    return (target.sum(axis=1, keepdims=True) * prob - target) * legal / len(z)


def envelope(values, slopes):
    top = max(values)
    active = [j for j, value in enumerate(values) if value == top]
    slope = max(slopes[j] for j in active)
    crossings = [
        (top - values[j]) / (slopes[j] - slope)
        for j in range(len(values))
        if slopes[j] > slope
    ]
    return top, slope, min(crossings) if crossings else None


def bellman(rewards, survival):
    value = Q(0)
    for r, a in reversed(list(zip(rewards, survival))):
        value = max(Q(0), r + a * value)
    return value


def prefix_value(rewards, survival, keep):
    weight, value = Q(1), Q(0)
    for r, a in list(zip(rewards, survival))[:keep]:
        value += weight * r
        weight *= a
    return value


def ema(values, rate):
    state = Q(0)
    for value in values:
        state = rate * state + (1 - rate) * value
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    rng = np.random.default_rng(SEED)
    checks = []

    # The symbolic field includes real coefficients with arbitrary target mass.
    t = sp.symbols("t", real=True)
    z = sp.symbols("z0:3", real=True)
    u = sp.symbols("u0:3", real=True)
    p = sp.symbols("p0:3", nonnegative=True)
    e = [sp.exp(a + t * b) for a, b in zip(z, u)]
    Z = sum(e)
    f = sum(p) * sp.log(Z) - sum(pp * (zz + t * uu) for pp, zz, uu in zip(p, z, u))
    mean = sum(ee * uu for ee, uu in zip(e, u)) / Z
    variance = sum(ee * uu**2 for ee, uu in zip(e, u)) / Z - mean**2
    first = sp.simplify(
        sp.diff(f, t) - (sum(p) * mean - sum(pp * uu for pp, uu in zip(p, u)))
    )
    second = sp.simplify(sp.diff(f, t, 2) - sum(p) * variance)
    assert first == second == 0
    checks.append(
        dict(
            claim="L3",
            check="three-action symbolic CE derivatives",
            residuals=[str(first), str(second)],
        )
    )

    max_ce_error = max_gram_error = max_inner_error = 0.0
    shapes = []
    input_digest = hashlib.sha256()
    for case in range(128):
        n, h, actions = (1, 3, 8)[case % 3], (1, 4, 7)[case % 3], (2, 5, 11)[case % 3]
        hidden = rng.normal(size=(n, h))
        augmented = np.column_stack([hidden, np.ones(n)])
        weights = rng.normal(scale=0.3, size=(actions, h + 1))
        direction = rng.normal(scale=0.2, size=weights.shape)
        logits = augmented @ weights.T
        legal = rng.random((n, actions)) > 0.25
        legal[:, 0] = True
        targets = rng.random((n, actions)) * legal
        targets /= targets.sum(axis=1, keepdims=True)
        targets *= rng.uniform(0.7, 1.3, size=(n, 1))
        # Retain actual float32 target masses as real inputs to the derivative.
        targets = targets.astype(np.float32).astype(np.float64)
        residual = head_residual(logits, targets, legal)
        grad = residual.T @ augmented
        derivative = float((grad * direction).sum())
        eps = 1e-5
        finite = (
            ce(logits + eps * (augmented @ direction.T), targets, legal)
            - ce(logits - eps * (augmented @ direction.T), targets, legal)
        ) / (2 * eps)
        error = abs(derivative - finite)
        assert error < 2e-9
        max_ce_error = max(max_ce_error, error)
        other = rng.normal(size=residual.shape)
        K = augmented @ augmented.T
        gram = K @ residual
        explicit = augmented @ grad.T
        gram_error = float(np.max(np.abs(gram - explicit)))
        inner = float((grad * (other.T @ augmented)).sum())
        implicit_inner = float(np.trace(residual.T @ K @ other))
        inner_error = abs(inner - implicit_inner)
        assert gram_error < 2e-12 and inner_error < 2e-12
        max_gram_error = max(max_gram_error, gram_error)
        max_inner_error = max(max_inner_error, inner_error)
        shapes.append([n, h, actions])
        for value in (augmented, weights, direction, legal, targets, other):
            input_digest.update(np.ascontiguousarray(value).tobytes())
    checks.extend(
        [
            dict(
                claim="L3",
                check="finite-sentinel masked gradient vs centered directional difference",
                cases=128,
                max_abs_error=max_ce_error,
                tolerance=2e-9,
                sentinel=-7.0,
                finite_scope="deterministic PCG64 sample; sampled shapes listed",
                shapes=shapes,
                generated_inputs_sha256=input_digest.hexdigest(),
            ),
            dict(
                claim="L4",
                check="explicit head vs sample Gram direction and inner product",
                cases=128,
                max_logit_abs_error=max_gram_error,
                max_inner_abs_error=max_inner_error,
                tolerance=2e-12,
            ),
        ]
    )

    # Symbolic rational head pullback, independent of floating tolerance.
    H = sp.Matrix([[1, 2, 1], [-1, 3, 1]])
    E = sp.Matrix(
        [
            [sp.Rational(1, 4), -sp.Rational(1, 2), sp.Rational(1, 4)],
            [-sp.Rational(1, 3), sp.Rational(1, 6), sp.Rational(1, 6)],
        ]
    )
    G, K = E.T * H, H * H.T
    assert H * G.T == K * E
    assert sum(x * x for x in G) == sp.trace(E.T * K * E)
    checks.append(
        dict(claim="L4", check="exact rational sample Gram witness", equal=True)
    )

    # Two endpoints suffice on a fixed best-envelope branch.
    certificate_cases = grid_values_checked = positive_certificates = 0
    for zz in itertools.product((-1, 0, 1), repeat=3):
        for uu in itertools.product((-1, 0, 1), repeat=3):
            gaps = (Q(1), Q(1, 2), Q(0))
            anchor = 2
            end = Q(1, 2)
            certificate = all(
                gaps[i] + zz[i] - zz[anchor] <= 0
                and gaps[i] + zz[i] - zz[anchor] + end * (uu[i] - uu[anchor]) <= 0
                for i in range(3)
            )
            certificate_cases += 1
            if certificate:
                positive_certificates += 1
                for q in range(17):
                    tt = end * Q(q, 16)
                    val = max(gaps[i] + zz[i] + tt * uu[i] for i in range(3)) - (
                        zz[anchor] + tt * uu[anchor]
                    )
                    assert val == 0
                    grid_values_checked += 1
    # One chosen subgradient can have the wrong sign for a tied max envelope.
    base = (Q(0), Q(0), Q(0))
    slopes = (Q(-1), Q(1), Q(0))
    _, right_slope, _ = envelope(base, slopes)
    assert right_slope == 1 and slopes[0] == -1
    checks.append(
        dict(
            claim="L5",
            check="fixed-anchor whole-segment certificates",
            cases=certificate_cases,
            certificates=positive_certificates,
            grid_values_checked=grid_values_checked,
            arithmetic="exact Fraction",
            tie_counterexample=dict(selected_slope=-1, actual_right_slope=1),
        )
    )

    # KKT for the SPD metric halfspace projection. This linearized problem's
    # minimizer is not asserted to decrease a nonsmooth hinge without its guard.
    max_kkt_error = 0.0
    for case in range(64):
        n = 1 + case % 8
        M = np.diag(rng.uniform(0.2, 2.0, size=n))
        inverse = np.diag(1 / np.diag(M))
        gb, gh = rng.normal(size=n), rng.normal(size=n)
        gamma = 0.05
        norm = float(gb @ inverse @ gb)
        cross = float(gb @ inverse @ gh)
        beta = max(0.0, gamma - cross / norm)
        d = -inverse @ (gh + beta * gb)
        constraint = float(gb @ d + gamma * norm)
        stationarity = np.max(np.abs(M @ d + gh + beta * gb))
        complementarity = abs(beta * constraint)
        assert constraint <= 2e-12 and stationarity < 2e-12 and complementarity < 2e-10
        max_kkt_error = max(max_kkt_error, float(stationarity), complementarity)
    checks.append(
        dict(
            claim="L6",
            check="SPD metric projection KKT",
            cases=64,
            max_residual=max_kkt_error,
        )
    )

    # Bellman versus every distinct deterministic retention stopping prefix.
    prefix_count = 0
    for case in range(80):
        horizon = case % 13
        rewards = [Q(int(x), 10) for x in rng.integers(-5, 11, size=horizon)]
        survival = [Q(int(x), 10) for x in rng.integers(0, 11, size=horizon)]
        optimum = max(prefix_value(rewards, survival, k) for k in range(horizon + 1))
        assert bellman(rewards, survival) == optimum
        perturbed = [
            r + Q(int(x), 100)
            for r, x in zip(rewards, rng.integers(-9, 10, size=horizon))
        ]
        weight, radius = Q(1), Q(0)
        for r, rh, a in zip(rewards, perturbed, survival):
            radius += weight * abs(r - rh)
            weight *= a
        assert abs(bellman(rewards, survival) - bellman(perturbed, survival)) <= radius
        prefix_count += horizon + 1
    checks.append(
        dict(
            claim="L8",
            check="Bellman and reward-error bound",
            cases=80,
            stopping_prefixes=prefix_count,
            horizon_range=[0, 12],
            arithmetic="exact Fraction",
        )
    )

    x = (Q(4, 5), Q(-1), Q(3, 10))
    opposite = tuple(-a for a in x)
    for rate in (Q(1, 2), Q(3, 4)):
        assert ema(x, rate) == ema(opposite, rate) == 0
    product_pos = ema(tuple(a * a for a in x), Q(1, 2))
    product_neg = ema(tuple(a * b for a, b in zip(x, opposite)), Q(1, 2))
    assert product_pos == Q(3, 8) and product_neg == -Q(3, 8)
    assert 14 * 7 + 7 + 7 + 1 == 12 * 8 + 8 + 8 + 1 == 113
    assert Q(1, 2) * product_pos == Q(3, 16)
    checks.append(
        dict(
            claim="L9",
            check="pair-product information witness",
            x=list(map(str, x)),
            marginal_emas="all zero at rates 1/2 and 3/4",
            product_traces=[str(product_pos), str(product_neg)],
            gross_toy_routing_value_per_gamma="3/16",
            matched_parameter_count=113,
            current_feature_at_next_query="zero for both histories; update after routing",
        )
    )

    aa, bb, cc = sp.symbols("a b c", nonnegative=True)
    A = sp.Matrix([[1 - aa - cc, cc], [bb, 1 - bb]])
    sums = list(A**2 * sp.ones(2, 1))
    assert sp.expand(sums[0] - (1 - aa * (2 - aa - cc))) == 0
    assert sp.expand(sums[1] - (1 - aa * bb)) == 0
    assert sp.factor((sp.eye(2) - A).det()) == aa * bb
    coupled_count = 0
    for a, b, c in itertools.product(
        (Q(1, 10), Q(1, 4), Q(1, 2)),
        (Q(1, 10), Q(1, 2), Q(1)),
        (Q(0), Q(1, 4), Q(1, 2)),
    ):
        if a + c > 1:
            continue
        state = (Q(0), Q(1))
        for uvalue in (Q(0), Q(1), Q(1, 3), Q(0), Q(1)):
            state = (
                (1 - a - c) * state[0] + c * state[1] + a * uvalue,
                b * state[0] + (1 - b) * state[1],
            )
            assert all(0 <= v <= 1 for v in state)
        coupled_count += 1
    checks.append(
        dict(
            claim="L10",
            check="coupled passive trace invariant box and two-step contraction",
            parameter_triples=coupled_count,
            row_sums_A2=[str(sp.factor(v)) for v in sums],
            induced_infinity_norm_A2="1-a*b under declared constraints",
            arithmetic="symbolic and Fraction",
        )
    )

    # Exact restricted-cost witness for the conditional amortization formula.
    binding, loading, residual = Q(7), Q(3), Q(1)
    margins = {n: n * (loading - residual) - binding for n in (0, 1, 3, 4)}
    assert margins[3] < 0 and margins[4] > 0
    checks.append(
        dict(
            claim="L2",
            check="tight conditional binding break-even witness",
            units="arbitrary common CPU-time unit",
            lower_bound={str(k): str(v) for k, v in margins.items()},
        )
    )

    result = dict(
        schema="origin156_theory_finite_checks/v1",
        seed=SEED,
        generator="NumPy PCG64",
        status="finite_assertions_verified",
        checks=checks,
        interpretation="Direct proofs are in THEORY156.md; finite samples are not universal proof or performance evidence.",
        not_executed=[
            "Torch/native parity",
            "training",
            "game campaign",
            "timing comparison",
        ],
    )
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            dict(
                status=result["status"],
                checks=len(checks),
                result=str(args.output),
                sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    main()
