#!/usr/bin/env python3
"""Finite reserve consumers for Origin158; no game or campaign training."""

from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import hashlib
import json
import math
import platform

import numpy as np


def expectation(values, probabilities):
    return sum(p * x for p, x in zip(probabilities, values))


def variance(values, probabilities):
    mu = expectation(values, probabilities)
    return sum(p * (x - mu) ** 2 for p, x in zip(probabilities, values))


def compressed_control():
    w = [F(1, 2)] * 2
    q = w
    gs = [F(1, 3), F(2, 3)]
    saved = [F(1, 4), F(1, 2)]
    gt = [F(1, 2), F(3, 4)]
    mu_saved = expectation(saved, w)
    mu_s = expectation(gs, w)
    values = [mu_saved + w[i] * (gt[i] - saved[i]) / q[i] for i in range(2)]
    bad = [mu_s + w[i] * (gt[i] - saved[i]) / q[i] for i in range(2)]
    at_refresh = [mu_saved + w[i] * (gs[i] - saved[i]) / q[i] for i in range(2)]
    assert expectation(values, q) == expectation(gt, w) == F(5, 8)
    assert expectation(bad, q) - expectation(gt, w) == F(1, 8)
    assert variance(at_refresh, q) == F(1, 576) > 0
    return {
        "arithmetic": "Fraction exact",
        "corrected_mean": str(expectation(values, q)),
        "mismatched_mean_bias": str(expectation(bad, q) - expectation(gt, w)),
        "quantized_refresh_variance": str(variance(at_refresh, q)),
        "scope": "arbitrary stored control needs its own weighted mean; quantized refresh is not zero variance",
    }


def precision_allocate(coefficients, budget, max_bits=6):
    states = {0: (F(0), ())}
    for a in coefficients:
        nxt = {}
        for spent, (dist, bits) in states.items():
            for b in range(max_bits + 1):
                new_spent = spent + b
                if new_spent > budget:
                    continue
                candidate = (dist + a / F(4**b), bits + (b,))
                if new_spent not in nxt or candidate < nxt[new_spent]:
                    nxt[new_spent] = candidate
        states = nxt
    return min((error, spent, bits) for spent, (error, bits) in states.items())


def precision_controls():
    a = [F(1), F(4), F(16)]
    for budget in range(10):
        actual = precision_allocate(a, budget)
        brute = min(
            (sum(a[i] / F(4 ** b[i]) for i in range(3)), sum(b), b)
            for b in product(range(7), repeat=3)
            if sum(b) <= budget
        )
        assert actual == brute
    best = precision_allocate(a, 6)
    uniform = sum(x / F(4**2) for x in a)
    assert best == (F(3, 4), 6, (1, 2, 3)) and uniform == F(21, 16)
    return {
        "arithmetic": "Fraction exact",
        "budgets_checked": 10,
        "finite_allocations_each": 7**3,
        "budget6_bits": list(best[2]),
        "budget6_bound": str(best[0]),
        "uniform2bit_bound": str(uniform),
        "scope": "optimal finite integer precision allocation for the declared additive error envelope, not actual runtime",
    }


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def taylor_control(rng):
    max_mean = 0.0
    max_excess = 0.0
    records = []
    for case in range(120):
        n = 3 + case % 5
        x = rng.uniform(-2, 2, n)
        nu = rng.uniform(0, 1.5, n)
        y1 = rng.random(n) * nu
        theta_s = float(rng.normal())
        delta = float(rng.uniform(-0.4, 0.4))
        q = rng.uniform(0.2, 1, n)
        q /= q.sum()
        w = np.ones(n) / n
        ps = sigmoid(theta_s * x)
        pt = sigmoid((theta_s + delta) * x)
        gs = (nu * ps - y1) * x
        gt = (nu * pt - y1) * x
        jac = nu * ps * (1 - ps) * x * x
        approx = gs + jac * delta
        mean_approx = np.dot(w, approx)
        values = mean_approx + (w / q) * (gt - approx)
        mu = np.dot(w, gt)
        centered = values - mu
        var = float(np.dot(q, centered * centered))
        M = nu * np.abs(x) ** 3 / (6 * math.sqrt(3))
        bound = float(delta**4 * np.sum(w * w * M * M / q) / 4)
        max_mean = max(max_mean, abs(float(np.dot(q, values)) - mu))
        max_excess = max(max_excess, var - bound)
        assert var <= bound + 2e-14
    x = np.array([-1.5, 0.5, 2.0])
    nu = np.array([0.8, 1.0, 1.2])
    ys = np.array([0.2, 0.6, 0.1])
    ts = 0.3
    p = sigmoid(ts * x)
    gs = (nu * p - ys) * x
    jac = nu * p * (1 - p) * x * x
    for d in [0.2, 0.1, 0.05]:
        gt = (nu * sigmoid((ts + d) * x) - ys) * x
        r = gt - gs - jac * d
        records.append(
            {
                "displacement": d,
                "ordinary_cv_variance": float(np.var(gt - gs)),
                "taylor_cv_variance": float(np.var(r)),
            }
        )
    assert max_mean < 2e-14
    return {
        "arithmetic": "binary64, explicit tolerances",
        "populations": 120,
        "max_mean_error": max_mean,
        "max_variance_envelope_excess": max_excess,
        "halving_witness": records,
        "scope": "scalar binary-logit second-order stored control; build and Hessian-vector costs remain payable",
    }


def antithetic_controls():
    results = []
    for name, z in [
        ("unsorted", [F(1), F(-1), F(-1), F(1)]),
        ("sorted", [F(-1), F(-1), F(1), F(1)]),
    ]:
        paired = [(z[j] + z[3 - j]) / 2 for j in range(4)]
        mean = expectation(paired, [F(1, 4)] * 4)
        var = variance(paired, [F(1, 4)] * 4)
        iid = variance(z, [F(1, 4)] * 4) / 2
        assert mean == 0
        results.append(
            {
                "order": name,
                "mean": str(mean),
                "pair_variance": str(var),
                "iid2_variance": str(iid),
            }
        )
    assert results[0]["pair_variance"] == "1" and results[1]["pair_variance"] == "0"
    return {
        "arithmetic": "Fraction exact",
        "grid_indices_enumerated": 8,
        "cases": results,
        "scope": "marginals preserved; vector covariance and ordering determine benefit, not antithetic naming",
    }


def poisson_control():
    P = [[F(3, 4), F(1, 4)], [F(1, 2), F(1, 2)]]
    pi = [F(2, 3), F(1, 3)]
    f = [F(0), F(3)]
    h = [F(-4, 3), F(8, 3)]
    mu = expectation(f, pi)
    T = 3
    assert expectation(h, pi) == 0
    for i in range(2):
        assert h[i] - expectation(h, P[i]) == f[i] - mu
    probs = []
    raw = []
    corrected = []
    martingale = []
    for tail in product(range(2), repeat=T):
        xs = (0,) + tail
        prob = F(1)
        for t in range(T):
            prob *= P[xs[t]][xs[t + 1]]
        sample = sum(f[xs[t]] for t in range(T)) / T
        correction = (h[xs[T]] - h[xs[0]]) / T
        noise = sum(h[xs[t + 1]] - expectation(h, P[xs[t]]) for t in range(T))
        assert sample - mu == (h[xs[0]] - h[xs[T]] + noise) / T
        probs.append(prob)
        raw.append(sample)
        corrected.append(sample + correction)
        martingale.append(noise)
    assert sum(probs) == 1 and expectation(martingale, probs) == 0
    assert (
        expectation(raw, probs) == F(9, 16) and expectation(corrected, probs) == mu == 1
    )
    return {
        "arithmetic": "Fraction exact",
        "fixed_horizon": T,
        "paths": len(probs),
        "initial_state": 0,
        "stationary_mean": str(mu),
        "raw_offstationary_mean": str(expectation(raw, probs)),
        "boundary_corrected_mean": str(expectation(corrected, probs)),
        "corrected_variance": str(variance(corrected, probs)),
        "scope": "known finite kernel reference control; no arbitrary replay or random-horizon unbiasedness claim",
    }


def row_eval(theta, H, Y, masks, w):
    loss = 0.0
    grad = np.zeros_like(theta)
    for h, y, m, weight in zip(H, Y, masks, w):
        logits = theta @ h
        legal = np.flatnonzero(m)
        maximum = np.max(logits[legal])
        e = np.exp(logits[legal] - maximum)
        p = np.zeros(len(y))
        p[legal] = e / e.sum()
        logZ = maximum + math.log(float(e.sum()))
        nu = float(y.sum())
        loss += weight * (nu * logZ - float(np.dot(y, logits)))
        grad += weight * np.outer(nu * p - y, h)
    return loss, grad


def coalesce(H, Y, masks, w):
    groups = {}
    for i in range(len(w)):
        key = (H[i].tobytes(), masks[i].tobytes())
        groups.setdefault(key, []).append(i)
    hg = []
    yg = []
    mg = []
    wg = []
    for ids in groups.values():
        mass = float(w[ids].sum())
        wg.append(mass)
        hg.append(H[ids[0]])
        mg.append(masks[ids[0]])
        yg.append(np.sum(w[ids, None] * Y[ids], axis=0) / mass)
    return np.array(hg), np.array(yg), np.array(mg), np.array(wg)


def coalescing_controls(rng):
    H = np.array(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0], [1.0, 1.0]]
    )
    masks = np.array(
        [[1, 1, 0], [1, 1, 0], [1, 0, 1], [1, 0, 1], [1, 1, 1], [1, 1, 1]], dtype=bool
    )
    Y = rng.random((6, 3)) * masks
    w = np.arange(1.0, 7.0)
    w /= w.sum()
    grouped = coalesce(H, Y, masks, w)
    max_loss = 0.0
    max_grad = 0.0
    for _ in range(100):
        theta = rng.normal(size=(3, 2))
        a, b = row_eval(theta, H, Y, masks, w)
        c, d = row_eval(theta, *grouped)
        max_loss = max(max_loss, abs(a - c))
        max_grad = max(max_grad, float(np.linalg.norm(b - d)))
    assert max_loss < 3e-14 and max_grad < 3e-14 and len(grouped[-1]) == 3
    theta = np.array([[1.0], [-1.0]])
    hh = np.ones((2, 1))
    yy = np.array([[0.0, 1.0], [1.0, 0.0]])
    mm = np.array([[1, 1], [1, 0]], dtype=bool)
    ww = np.array([0.5, 0.5])
    true, _ = row_eval(theta, hh, yy, mm, ww)
    wrong, _ = row_eval(
        theta,
        np.ones((1, 1)),
        np.array([[0.5, 0.5]]),
        np.ones((1, 2), dtype=bool),
        np.ones(1),
    )
    assert abs(true - wrong) > 0.01
    return {
        "arithmetic": "binary64, explicit tolerances",
        "heads_checked": 100,
        "rows_before": 6,
        "rows_after": 3,
        "max_loss_difference": max_loss,
        "max_gradient_difference": max_grad,
        "mask_omission_counterexample_loss_error": abs(true - wrong),
        "scope": "exact-real fixed-head objective identity; binary reductions may reassociate",
    }


def elementary(weights, k):
    if k < 0:
        return F(0)
    dp = [F(1)] + [F(0)] * k
    for x in weights:
        for j in range(k, 0, -1):
            dp[j] += x * dp[j - 1]
    return dp[k]


def rejective_controls():
    cases = 0
    sample_record = None
    for n in range(2, 7):
        weights = [F(i + 1) for i in range(n)]
        gradients = [F((-1) ** i * (i + 1), 3) for i in range(n)]
        for m in range(1, n + 1):
            Z = elementary(weights, m)
            inclusion = [
                weights[i] * elementary(weights[:i] + weights[i + 1 :], m - 1) / Z
                for i in range(n)
            ]
            pair = [[F(0)] * n for _ in range(n)]
            for i in range(n):
                for j in range(n):
                    pair[i][j] = (
                        inclusion[i]
                        if i == j
                        else weights[i]
                        * weights[j]
                        * elementary(
                            [weights[k] for k in range(n) if k not in (i, j)], m - 2
                        )
                        / Z
                    )
            probs = []
            estimators = []
            emp_inc = [F(0)] * n
            for subset in combinations(range(n), m):
                prob = math.prod(weights[i] for i in subset) / Z
                estimate = sum(gradients[i] / (n * inclusion[i]) for i in subset)
                for i in subset:
                    emp_inc[i] += prob
                probs.append(prob)
                estimators.append(estimate)
            mu = sum(gradients) / n
            form = sum(
                (pair[i][j] - inclusion[i] * inclusion[j])
                * gradients[i]
                * gradients[j]
                / (n * n * inclusion[i] * inclusion[j])
                for i in range(n)
                for j in range(n)
            )
            assert sum(probs) == 1 and emp_inc == inclusion and sum(inclusion) == m
            assert (
                expectation(estimators, probs) == mu
                and variance(estimators, probs) == form
            )
            if m == n:
                assert form == 0
            if (n, m) == (4, 2):
                sample_record = {
                    "inclusion": [str(x) for x in inclusion],
                    "mean": str(mu),
                    "variance": str(form),
                }
            cases += 1
    n = 5
    m = 2
    g = [F(i + 1) for i in range(n)]
    values = [sum(g[i] for i in s) / m for s in combinations(range(n), m)]
    p = [F(1, len(values))] * len(values)
    wor = variance(values, p)
    iid = variance(g, [F(1, n)] * n) / m
    assert wor == F(n - m, n - 1) * iid == F(3, 4)
    return {
        "arithmetic": "Fraction exact",
        "finite_population_designs": cases,
        "weighted_example": sample_record,
        "uniform_wor_variance": str(wor),
        "uniform_iid_variance": str(iid),
        "scope": "exact rejective-design inclusion probabilities; production finite-grid realization is not implemented",
    }


def loo_controls():
    q = [F(1, 6), F(1, 3), F(1, 2)]
    w = [F(1, 3)] * 3
    gs = [F(-1), F(0), F(2)]
    gt = [F(-2), F(1), F(3)]
    Gs = [w[i] * gs[i] / q[i] for i in range(3)]
    Gt = [w[i] * gt[i] / q[i] for i in range(3)]
    mu_s = sum(w[i] * gs[i] for i in range(3))
    mu_t = sum(w[i] * gt[i] for i in range(3))
    m = 3
    probs = []
    ys = []
    raw = []
    for indices in product(range(3), repeat=m):
        probs.append(math.prod(q[i] for i in indices))
        terms = []
        for b, i in enumerate(indices):
            others = [indices[j] for j in range(m) if j != b]
            num = sum((Gt[j] - mu_s) * (Gs[j] - mu_s) for j in others)
            den = F(1, 7) + sum((Gs[j] - mu_s) ** 2 for j in others)
            beta = max(F(0), min(F(1), num / den))
            terms.append(Gt[i] - beta * (Gs[i] - mu_s))
        ys.append(sum(terms) / m)
        raw.append(sum(Gt[i] for i in indices) / m)
    assert sum(probs) == 1 and expectation(ys, probs) == mu_t
    adverse = []
    for z1, z2 in product([F(-1), F(1)], repeat=2):
        beta1 = (1 + z2) / 2
        beta2 = (1 + z1) / 2
        adverse.append(-(beta1 * z1 + beta2 * z2) / 2)
    badmean = expectation(adverse, [F(1, 4)] * 4)
    badvar = variance(adverse, [F(1, 4)] * 4)
    assert badmean == 0 and badvar == F(3, 8)
    return {
        "arithmetic": "Fraction exact",
        "iid_batch_paths": len(probs),
        "mean": str(mu_t),
        "loo_variance": str(variance(ys, probs)),
        "raw_variance": str(variance(raw, probs)),
        "bounded_coefficient_counterexample": {
            "mean": str(badmean),
            "variance": str(badvar),
            "raw_variance": "0",
        },
        "scope": "LOO restores centering, not independent terms or universal variance improvement",
    }


def target_moment(theta, H, nu, T, masks, w):
    loss = -float(np.sum(theta * T))
    grad = -T.copy()
    for h, mass, mask, weight in zip(H, nu, masks, w):
        z = theta @ h
        legal = np.flatnonzero(mask)
        mx = np.max(z[legal])
        e = np.exp(z[legal] - mx)
        p = np.zeros(len(z))
        p[legal] = e / e.sum()
        loss += weight * mass * (mx + math.log(float(e.sum())))
        grad += weight * mass * np.outer(p, h)
    return loss, grad


def target_moment_controls(rng):
    H = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    nu = np.array([0.8, 1.1, 1.3])
    Y = np.column_stack([nu / 2, nu / 2])
    w = np.ones(3) / 3
    delta = 0.1 * np.array([-1.0, -1.0, 1.0])
    Y2 = Y + np.column_stack([delta, -delta])
    masks = np.ones((3, 2), dtype=bool)
    T = np.einsum("i,ia,id->ad", w, Y, H)
    T2 = np.einsum("i,ia,id->ad", w, Y2, H)
    assert np.max(np.abs(T - T2)) < 1e-15 and not np.array_equal(Y, Y2)
    max_loss = 0.0
    max_grad = 0.0
    max_alt = 0.0
    for _ in range(100):
        theta = rng.normal(size=(2, 2))
        a, b = row_eval(theta, H, Y, masks, w)
        c, d = target_moment(theta, H, nu, T, masks, w)
        e, f = row_eval(theta, H, Y2, masks, w)
        max_loss = max(max_loss, abs(a - c))
        max_grad = max(max_grad, float(np.linalg.norm(b - d)))
        max_alt = max(max_alt, abs(a - e), float(np.linalg.norm(b - f)))
    assert max(max_loss, max_grad, max_alt) < 3e-14
    changed = H.copy()
    changed[0, 1] += 0.5
    theta = np.array([[0.3, 0.2], [-0.4, 0.1]])
    _, fresh = row_eval(theta, changed, Y, masks, w)
    _, stale = target_moment(theta, changed, nu, T, masks, w)
    stale_error = float(np.linalg.norm(fresh - stale))
    assert stale_error > 0.01
    return {
        "arithmetic": "binary64, explicit tolerances",
        "heads_checked": 100,
        "max_loss_residual": max_loss,
        "max_gradient_residual": max_grad,
        "different_target_same_statistic_residual": max_alt,
        "changed_feature_stale_statistic_gradient_error": stale_error,
        "scope": "CE sufficient statistic for fixed features/masks/masses; raw or damped per-row gradients may still need targets",
    }


def main():
    rng = np.random.default_rng(15802010)
    result = {
        "C02": compressed_control(),
        "C03": precision_controls(),
        "C04": taylor_control(rng),
        "C05": antithetic_controls(),
        "C06": poisson_control(),
        "C07": coalescing_controls(rng),
        "C08": rejective_controls(),
        "C09": loo_controls(),
        "C10": target_moment_controls(rng),
    }
    source = Path(__file__)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    for stage, data in result.items():
        out = {
            "schema": "origin158_reserve_prototype_check/v1",
            "stage": stage,
            "status": "passed",
            "new_campaign_empirical_credit": 0,
            "source_sha256": digest,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "random_seed": 15802010,
            **data,
        }
        source.with_name(stage + "_CHECK.json").write_text(
            json.dumps(out, indent=2, sort_keys=True) + "\n"
        )
        print(stage, json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
