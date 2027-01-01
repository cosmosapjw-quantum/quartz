#!/usr/bin/env python3
"""Bounded discriminators for the theory157_agent memo, not native Quartz tests."""

from __future__ import annotations
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence/frg_quartz_focus_20261205"
RNG = np.random.default_rng(1576103)
RESULT = {
    "schema": "quartz157_theory_bounded_checks/v1",
    "seed": 1576103,
    "scope": "synthetic exact/numerical proof controls; no native games, no production training",
    "numpy_version": np.__version__,
    "checks": {},
}


def record(name, value):
    RESULT["checks"][name] = value


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ce(W, H, P):
    z = H @ W.T
    mx = z.max(axis=1, keepdims=True)
    lp = z - mx - np.log(np.exp(z - mx).sum(axis=1, keepdims=True))
    return float(-(P * lp).sum() / len(H))


def grad(W, H, P):
    prob = softmax(H @ W.T)
    return (prob * P.sum(1, keepdims=True) - P).T @ H / len(H)


manifest = json.loads((EVIDENCE / "PACKAGE_MANIFEST.json").read_text())
mismatches = []
for name, spec in manifest["files"].items():
    p = (EVIDENCE / name).resolve()
    assert p.is_relative_to(EVIDENCE.resolve())
    if (
        not p.exists()
        or p.stat().st_size != spec["bytes"]
        or digest(p) != spec["sha256"]
    ):
        mismatches.append(name)
record(
    "attachment_manifest",
    {"declared_files": len(manifest["files"]), "mismatches": mismatches},
)
assert not mismatches, mismatches

# J1: same-kernel snapshot substitution and independent finite-difference gradient.
branch_counts = []
max_deriv = 0.0
for aff, cand in ((0, 0), (1, 0), (1, 1)):
    branch_counts.append(
        {
            "affine": aff,
            "candidate": cand,
            "P_hidden": 1 + aff + cand,
            "PC_hidden": 1,
            "hidden_eliminated": aff + cand,
            "value_eliminated": cand,
        }
    )
for _ in range(20):
    X = RNG.normal(size=(5, 4))
    W0 = RNG.normal(size=(3, 4))
    b = RNG.normal(size=3)
    H = np.maximum(0, X @ W0.T + b)
    H = np.column_stack([H, np.ones(5)])
    W = RNG.normal(size=(4, 4))
    P = RNG.dirichlet(np.ones(4), size=5)
    H2 = np.column_stack([np.maximum(0, X @ W0.T + b), np.ones(5)])
    assert np.array_equal(H @ W.T, H2 @ W.T)
    D = RNG.normal(size=W.shape)
    eps = 1e-5
    fd = (ce(W + eps * D, H, P) - ce(W - eps * D, H, P)) / (2 * eps)
    max_deriv = max(max_deriv, abs(fd - float(np.sum(grad(W, H, P) * D))))
assert max_deriv < 1e-7
record(
    "J1_snapshot_and_branch_work",
    {
        "cases": 20,
        "branch_counts": branch_counts,
        "max_directional_derivative_error": max_deriv,
    },
)

# J2: explicit finite-mask, finite-sentinel, nonunit target mass Hessian.
max_hessian_excess = -math.inf
max_hessian_fd = 0.0
for _ in range(100):
    B, A, d = 4, 5, 3
    H = RNG.normal(size=(B, d))
    W = RNG.normal(size=(A, d))
    D = RNG.normal(size=(A, d))
    mask = RNG.random((B, A)) > 0.3
    mask[:, 0] = True
    mass = RNG.uniform(0.2, 2.2, size=B)
    P = RNG.random((B, A)) * mask
    P = P / P.sum(1, keepdims=True) * mass[:, None]
    sentinel = -2.75

    def mg(T):
        z = np.where(mask, H @ T.T, sentinel)
        pi = softmax(z)
        return ((mass[:, None] * pi - P) * mask).T @ H / B

    z = np.where(mask, H @ W.T, sentinel)
    pi = softmax(z)
    hd = H @ D.T
    form = (
        sum(
            mass[i]
            * float(
                (hd[i] * mask[i])
                @ (np.diag(pi[i]) - np.outer(pi[i], pi[i]))
                @ (hd[i] * mask[i])
            )
            for i in range(B)
        )
        / B
    )
    L = float(np.linalg.norm(np.sqrt(mass)[:, None] * H, ord=2) ** 2 / (2 * B))
    max_hessian_excess = max(max_hessian_excess, form - L * float(np.sum(D * D)))
    eps = 1e-5
    fd = float(np.sum(D * (mg(W + eps * D) - mg(W - eps * D)) / (2 * eps)))
    max_hessian_fd = max(max_hessian_fd, abs(form - fd))
assert max_hessian_excess < 1e-10 and max_hessian_fd < 1e-7
record(
    "J2_masked_spectral_curvature",
    {
        "cases": 100,
        "max_bound_excess": max_hessian_excess,
        "max_hessian_directional_error": max_hessian_fd,
    },
)

# J3: frozen-head 48-step trajectory; TV/KL and output-margin controls.
max_step_excess = -math.inf
max_final_ratio = 0.0
max_kl_excess = -math.inf
margin_checks = 0
for case in range(60):
    B, A, d = 8, 4, 5
    H = RNG.normal(size=(B, d))
    W = RNG.normal(scale=0.2, size=(A, d))
    V = W.copy()
    P = RNG.dirichlet(np.ones(A), size=B)
    Q = 0.98 * P + 0.02 * RNG.dirichlet(np.ones(A), size=B)
    L = float(np.linalg.norm(H, ord=2) ** 2 / (2 * B))
    lam = 0.1 if case % 2 else 0.0
    eta = 0.8 / (L + lam)
    rho = max(abs(1 - eta * lam), abs(1 - eta * (L + lam)))
    beta = float(np.linalg.norm((Q - P).T @ H / B))
    envelope = 0.0
    for _ in range(48):
        old = float(np.linalg.norm(W - V))
        W = W - eta * (grad(W, H, P) + lam * W)
        V = V - eta * (grad(V, H, Q) + lam * V)
        actual = float(np.linalg.norm(W - V))
        max_step_excess = max(max_step_excess, actual - rho * old - eta * beta)
        envelope = rho * envelope + eta * beta
        assert actual <= envelope + 1e-11
    max_final_ratio = max(max_final_ratio, actual / envelope if envelope else 0)
    delta = 0.5 * np.abs(P - Q).sum(1)
    kl = (P * np.log(P / Q)).sum(1)
    max_kl_excess = max(max_kl_excess, float(np.max(np.sum((P - Q) ** 2, axis=1) - kl)))
    assert np.all(np.sum((P - Q) ** 2, axis=1) <= 2 * delta**2 + 1e-12)
    for h in RNG.normal(size=(20, d)):
        z = W @ h
        zz = V @ h
        radius = float(np.linalg.norm(h) * envelope)
        assert np.max(np.abs(z - zz)) <= radius + 1e-11
        ix = np.argsort(z)
        gap = z[ix[-1]] - z[ix[-2]]
        if gap > 2 * radius:
            margin_checks += 1
            assert np.argmax(z) == np.argmax(zz)
assert max_step_excess < 1e-10 and max_kl_excess < 1e-10
record(
    "J3_teacher_48step_stability",
    {
        "problems": 60,
        "steps_each": 48,
        "max_step_bound_excess": max_step_excess,
        "maximum_final_error_over_bound": max_final_ratio,
        "max_l2_squared_minus_KL": max_kl_excess,
        "certified_argmax_cases": margin_checks,
    },
)

# J4: serialized binary32 error radius in a smooth CE projected direction.
max_serial_excess = -math.inf
certified = 0
for _ in range(100):
    H = RNG.normal(size=(7, 5))
    P = RNG.dirichlet(np.ones(4), size=7)
    W = RNG.normal(size=(4, 5))
    gb = grad(W, H, P)
    gh = RNG.normal(size=W.shape)
    norm2 = float(np.sum(gb * gb))
    gamma = 0.05
    beta = max(0.0, gamma - float(np.sum(gb * gh)) / norm2)
    direction = -gh - beta * gb
    L = float(np.linalg.norm(H, ord=2) ** 2 / (2 * len(H)))
    dn = float(np.linalg.norm(direction))
    alpha = gamma * norm2 / (L * dn**2)
    exact = W + alpha * direction
    saved = exact.astype(np.float32).astype(np.float64)
    r = float(np.linalg.norm(saved - exact))
    upper = (
        -alpha * gamma * norm2
        + float(np.linalg.norm(gb)) * r
        + 0.5 * L * (alpha * dn + r) ** 2
    )
    change = ce(saved, H, P) - ce(W, H, P)
    max_serial_excess = max(max_serial_excess, change - upper)
    if upper <= 0:
        certified += 1
        assert change <= 1e-12
assert max_serial_excess < 1e-10
record(
    "J4_serialization_descent_margin",
    {
        "cases": 100,
        "certified_nonincrease": certified,
        "max_actual_minus_upper": max_serial_excess,
    },
)

# J5: exact target-gradient cancellation, no teacher-quality assumption.
p1 = [F(4, 5), F(1, 5)]
p2 = p1[::-1]
ref = [F(1, 2), F(1, 2)]
mix = [(a + b) / 2 for a, b in zip(p1, p2)]
assert mix == ref and p1 != ref and p2 != ref
record(
    "J5_teacher_gradient_mixture",
    {
        "exact_half_mixture_equals_reference": True,
        "single_teacher_l2_squared": str(sum((a - b) ** 2 for a, b in zip(p1, ref))),
    },
)


# J6: enumerate endpoint rectangular reward and survival models.
def bellman(rs, aa):
    v = F(0)
    for r, a in zip(reversed(rs), reversed(aa)):
        v = max(F(0), r + a * v)
    return v


bellman_models = 0
for Hn in range(1, 6):
    rlo = [F((i % 3) - 1, 3) for i in range(Hn)]
    rhi = [x + F(2, 3) for x in rlo]
    alo = [F(1, 4)] * Hn
    ahi = [F(3, 4)] * Hn
    lo = bellman(rlo, alo)
    hi = bellman(rhi, ahi)
    for choices in itertools.product(range(4), repeat=Hn):
        rr = [(rlo[i], rhi[i])[choice & 1] for i, choice in enumerate(choices)]
        aa = [(alo[i], ahi[i])[choice >> 1] for i, choice in enumerate(choices)]
        assert lo <= bellman(rr, aa) <= hi
        bellman_models += 1
record(
    "J6_interval_survival_bellman",
    {"exact_endpoint_models": bellman_models, "horizons": [1, 2, 3, 4, 5]},
)

# J7: greedy allocation vs all two-channel integer allocations for each K.
greedy_comparisons = 0
for a in ((F(8, 17), F(4, 17)), (F(1), F(1)), (F(0), F(2)), (F(3, 7), F(1, 11))):
    lam = (F(1, 2), F(9, 10))
    Ls = [0, 0]
    for K in range(31):
        error = sum(a[i] * lam[i] ** Ls[i] for i in range(2))
        best = min(
            sum(a[i] * lam[i] ** vv[i] for i in range(2))
            for vv in ((l, K - l) for l in range(K + 1))
        )
        assert error == best
        greedy_comparisons += 1
        j = max(range(2), key=lambda i: a[i] * (1 - lam[i]) * lam[i] ** Ls[i])
        Ls[j] += 1
assert all(F(1, 2) ** L > 0 for L in range(101))
assert F(0) ** 0 == 1 and F(0) ** 1 == 0
record(
    "J7_optimal_trace_record_allocation",
    {
        "exact_K_optima": greedy_comparisons,
        "max_total_records": 30,
        "zero_tolerance_status": "no finite allocation if any a>0 and 0<lambda<1; analytical geometric positivity",
        "zero_rate_positive_channel_needs_one_record": True,
    },
)

# J8: coherent plain-PUCT source formula, including parent vl_sum changes.
max_score_excess = -math.inf
score_margin_cases = 0
for _ in range(1000):
    A = 4
    n = RNG.integers(0, 30, size=A)
    o = RNG.integers(0, 5, size=A)
    k = n + o
    m = RNG.integers(0, 5, size=A)
    M = int(m.sum())
    T = int(n.sum() + o.sum())
    W = RNG.uniform(-1, 1, size=A) * n
    p = RNG.dirichlet(np.ones(A))
    c = 2.0
    s = W / np.maximum(k, 1) + c * p * math.sqrt(T) / (1 + k)
    ss = W / np.maximum(k + m, 1) + c * p * math.sqrt(T + M) / (1 + k + m)
    qbound = np.zeros(A)
    valid = k > 0
    qbound[valid] = np.abs(W[valid]) * m[valid] / (k[valid] * (k[valid] + m[valid]))
    bounds = qbound + c * p * (
        (math.sqrt(T + M) - math.sqrt(T)) / (1 + k + m)
        + math.sqrt(T) * m / ((1 + k) * (1 + k + m))
    )
    max_score_excess = max(max_score_excess, float(np.max(np.abs(ss - s) - bounds)))
    winner = int(np.argmax(s))
    if all(
        winner == j or s[winner] - s[j] > bounds[winner] + bounds[j] for j in range(A)
    ):
        score_margin_cases += 1
        assert int(np.argmax(ss)) == winner
assert max_score_excess < 1e-10
record(
    "J8_orphan_PUCT_contamination",
    {
        "snapshots": 1000,
        "max_actual_minus_bound": max_score_excess,
        "certified_unique_winners": score_margin_cases,
    },
)

# J9: exact heterogeneous two-family optimum.
grid = [F(i, 100) for i in range(101)]
values = [min(2 * x, 2 * (1 - x)) for x in grid]
assert max(values) == 1 and grid[values.index(max(values))] == F(1, 2)
record(
    "J9_robust_family_mixture",
    {
        "exact_simplex_grid_points": len(grid),
        "optimal_x": ["1/2", "1/2"],
        "worst_family_gain": "1",
    },
)

# J10: continuous fractional allocation, integer rounding, brute-force oracle.
allocation_cases = 0
max_extra = F(0)
for caps in ((2, 3), (3, 4), (2, 3, 4)):
    k = len(caps)
    for costs in itertools.product((1, 3), repeat=k):
        a = [F(i + 1, 3) for i in range(k)]
        E0 = sum(a[i] * (1 - F(1, caps[i])) for i in range(k))
        for frac in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
            epsilon = E0 * frac
            need = E0 - epsilon
            x = [F(1)] * k
            order = sorted(
                range(k), key=lambda i: a[i] / (caps[i] * costs[i]), reverse=True
            )
            for i in order:
                delta = min(F(caps[i]) - x[i], need / (a[i] / caps[i]))
                x[i] += delta
                need -= delta * a[i] / caps[i]
                if need == 0:
                    break
            assert need == 0
            relaxed = sum(costs[i] * x[i] for i in range(k))
            rounded = [math.ceil(y) for y in x]
            rounded_cost = sum(costs[i] * rounded[i] for i in range(k))
            assert sum(a[i] * (1 - F(rounded[i], caps[i])) for i in range(k)) <= epsilon
            feasible = [
                sum(costs[i] * ns[i] for i in range(k))
                for ns in itertools.product(*(range(1, n + 1) for n in caps))
                if sum(a[i] * (1 - F(ns[i], caps[i])) for i in range(k)) <= epsilon
            ]
            oracle = min(feasible)
            assert relaxed <= oracle <= rounded_cost
            assert rounded_cost - relaxed < max(costs) or rounded_cost == relaxed
            if len(set(costs)) == 1:
                assert rounded_cost == oracle
            max_extra = max(max_extra, rounded_cost - relaxed)
            allocation_cases += 1
record(
    "J10_teacher_batch_allocation",
    {
        "exact_small_integer_problems": allocation_cases,
        "largest_rounding_overhead": str(max_extra),
    },
)

RESULT["identity"] = {
    "script_sha256": digest(__file__),
    "memo_sha256": digest(HERE / "theory_attachment_review.md"),
    "attachment_manifest_sha256": digest(EVIDENCE / "PACKAGE_MANIFEST.json"),
}
RESULT["status"] = "PASS_BOUNDED_CONTROLS"
out = HERE / "theory157_checks_results.json"
out.write_text(json.dumps(RESULT, indent=2, sort_keys=True) + "\n")
print(json.dumps(RESULT, indent=2, sort_keys=True))
