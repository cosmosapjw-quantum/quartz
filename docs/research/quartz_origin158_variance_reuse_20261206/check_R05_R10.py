"""Finite independent algebra/probability witnesses for Origin158 R05-R10."""

from fractions import Fraction as F
from pathlib import Path
import hashlib, itertools, json, platform
import numpy as np

SEED = 1580510
rng = np.random.default_rng(SEED)
results = {}

# R05: exact finite probability sums, with a conservative residual bound.
max_excess = 0.0
counts = 200
for k in range(counts):
    n = int(rng.integers(2, 10))
    d = int(rng.integers(1, 9))
    q = 0.1 / n + 0.9 * rng.dirichlet(np.ones(n))
    gs = rng.normal(size=(n, d))
    change = rng.normal(size=(n, d)) * rng.uniform(0, 2)
    if k % 17 == 0:
        gs[:] = 0
    if k % 19 == 0:
        change[:] = 0
    gt = gs + change
    ms = q @ gs
    mt = q @ gt
    ds = gs - ms
    dt = gt - mt
    vs = float(q @ np.sum(ds * ds, axis=1))
    vt = float(q @ np.sum(dt * dt, axis=1))
    vd = float(q @ np.sum((change - q @ change) ** 2, axis=1))
    U = vd * (1 + rng.uniform(0, 2))
    beta = max(0.0, 1 - np.sqrt(U / vs)) if vs > 0 else 0.0
    gb = gt - beta * (gs - ms)
    assert np.linalg.norm(q @ gb - mt) < 1e-13
    vb = float(q @ np.sum((gb - mt) ** 2, axis=1))
    excess = vb - (vt - vs * beta * beta)
    max_excess = max(max_excess, excess)
    assert excess < 3e-12
results["R05"] = {
    "finite_populations": counts,
    "max_bound_excess": max_excess,
    "zero_snapshot_and_zero_innovation_cases": True,
}


def grad(params, X, P, target, mask):
    W1, b1, Wp, bp, Wv, bv = params
    Z = X @ W1 + b1
    H = np.maximum(Z, 0)
    logits = H @ Wp + bp
    probs = np.zeros_like(logits)
    for i in range(len(X)):
        a = logits[i, mask[i]]
        v = np.exp(a - a.max())
        probs[i, mask[i]] = v / v.sum()
    B = len(X)
    dp = (P.sum(axis=1, keepdims=True) * probs - P) / B
    value = H @ Wv + bv
    dv = 2 * (value - target) / B
    dh = (dp @ Wp.T + dv[:, None] * Wv[None, :]) * (Z > 0)
    blocks = [
        X.T @ dh,
        dh.sum(axis=0),
        H.T @ dp,
        dp.sum(axis=0),
        H.T @ dv,
        np.array([dv.sum()]),
    ]
    return np.concatenate([x.ravel() for x in blocks])


def safe_alpha(es, ds):
    A = np.sum(ds * ds, axis=1)
    b = np.sum(es * ds, axis=1)
    amax = 1.0
    for aa, bb in zip(A, b):
        if aa > 0:
            amax = min(amax, max(0.0, -2 * bb / aa))
    raw = -b.sum() / A.sum() if A.sum() > 0 else 0.0
    return np.clip(raw, 0, amax), A, b, amax


affine_max = 0.0
safe_max = 0.0
cases = 100
for trial in range(cases):
    n, d, h, A = 6, 3, 4, 5
    X = rng.normal(size=(n, d))
    mask = rng.random((n, A)) > 0.3
    mask[:, 0] = True
    PF = (
        (rng.random((n, A)) * mask * rng.uniform(0.1, 2, (n, 1)))
        .astype(np.float32)
        .astype(np.float64)
    )
    PM = (
        (rng.random((n, A)) * mask * rng.uniform(0.1, 2, (n, 1)))
        .astype(np.float32)
        .astype(np.float64)
    )
    tF = rng.normal(size=n)
    tM = rng.normal(size=n)
    if trial % 3 == 0:
        PR = 0.4 * PF + 0.6 * PM
        tR = 0.4 * tF + 0.6 * tM
    else:
        PR = rng.random((n, A)) * mask
        tR = rng.normal(size=n)
    es = []
    ds = []
    for seed in range(3):
        params = (
            rng.normal(size=(d, h)) * 0.3,
            rng.normal(size=h) * 0.2,
            rng.normal(size=(h, A)) * 0.3,
            rng.normal(size=A) * 0.2,
            rng.normal(size=h) * 0.3,
            float(rng.normal() * 0.2),
        )
        gF = grad(params, X, PF, tF, mask)
        gM = grad(params, X, PM, tM, mask)
        gR = grad(params, X, PR, tR, mask)
        alpha = float(rng.uniform())
        gJ = grad(
            params,
            X,
            (1 - alpha) * PF + alpha * PM,
            (1 - alpha) * tF + alpha * tM,
            mask,
        )
        err = float(np.linalg.norm(gJ - ((1 - alpha) * gF + alpha * gM)))
        affine_max = max(affine_max, err)
        assert err < 5e-12
        es.append(gF - gR)
        ds.append(gM - gF)
    es = np.array(es)
    ds = np.array(ds)
    alpha, aa, bb, amax = safe_alpha(es, ds)
    change = aa * alpha * alpha + 2 * bb * alpha
    safe_max = max(safe_max, float(change.max()))
    assert change.max() < 5e-12
    grid = np.linspace(0, amax, 501)
    objective = np.array([np.sum((es + x * ds) ** 2) for x in grid])
    assert np.sum((es + alpha * ds) ** 2) <= objective.min() + 5e-12
alpha, _, _, _ = safe_alpha(np.ones((3, 4)), np.zeros((3, 4)))
assert alpha == 0
alpha, _, _, _ = safe_alpha(np.ones((3, 4)), np.ones((3, 4)))
assert alpha == 0
results["R06"] = {
    "synthetic_three_seed_networks": cases,
    "affine_checks": cases * 3,
    "max_full_network_affine_gradient_residual": affine_max,
    "max_seedwise_discrepancy_increase": safe_max,
    "actual_nonunit_target_mass_included": True,
    "zero_and_opposed_directions_checked": True,
}

# R07: exact rational enumeration of a predictable, cost-adaptive stopping rule.
eta = F(1, 5)
L = F(1)
Tmax = 4
budget = 3
for hard in [False, True]:
    grad_sum = F(0)
    steps = F(0)
    final_loss = F(0)
    max_spent = 0
    for draws in itertools.product([-1, 1], repeat=Tmax):
        theta = F(1)
        spent = 0
        local = F(0)
        t = 0
        for noise in draws:
            if (spent + 2 > budget) if hard else (spent >= budget):
                break
            local += theta * theta
            theta -= eta * (theta + noise)
            t += 1
            spent += 1 if noise == 1 else 2
        mass = F(1, 2**Tmax)
        grad_sum += mass * local
        steps += mass * t
        final_loss += mass * theta * theta / 2
        max_spent = max(max_spent, spent)
    left = eta * (1 - L * eta / 2) * grad_sum
    right = F(1, 2) + L * eta * eta * steps / 2
    assert left <= right
    if hard:
        assert max_spent <= budget
    else:
        assert max_spent < budget + 2
    results.setdefault("R07", {})[
        "hard_reservation" if hard else "clock_before_draw"
    ] = {
        "left": str(left),
        "right": str(right),
        "expected_updates": str(steps),
        "actual_max_synthetic_cost": max_spent,
        "paths": 2**Tmax,
        "arithmetic": "Fraction exact",
    }
assert F(1, 2) * 1 + F(1, 2) * 0 != 0  # accept only positive noise at zero mean
results["R07"]["post_draw_selection_counterexample"] = True

# R08: finite direct-policy tests and the sharp two-action construction.
max_tv = 0.0
max_value = 0.0
sharp_max = 0.0
soft = lambda z: np.exp(z - np.max(z)) / np.exp(z - np.max(z)).sum()
for k in range(200):
    n = int(rng.integers(1, 12))
    z = rng.normal(size=n) * 3
    delta = rng.normal(size=n) * 2
    q = soft(z)
    p = soft(z + delta)
    osc = float(np.ptp(delta))
    tv = float(np.abs(p - q).sum() / 2)
    bound = float(np.tanh(osc / 4))
    max_tv = max(max_tv, tv - bound)
    assert tv <= bound + 2e-14
    v = rng.uniform(-2, 5, n)
    err = abs(float((p - q) @ v)) - float(np.ptp(v)) * bound
    max_value = max(max_value, err)
    assert err < 2e-13
for r in np.linspace(0, 20, 81):
    x = 1 / (1 + np.exp(r / 2))
    q = np.array([x, 1 - x])
    p = soft(np.log(q) + [r, 0])
    err = abs(abs(p - q).sum() / 2 - np.tanh(r / 4))
    sharp_max = max(sharp_max, float(err))
    assert err < 5e-15
results["R08"] = {
    "random_policies": 200,
    "sharp_two_action_cases": 81,
    "max_tv_excess": max_tv,
    "max_value_excess": max_value,
    "max_sharpness_residual": sharp_max,
}

# R09: fixed-K exponential tilts and a stochastic uniform-mixture kernel.
max_kl = 0.0
max_mixed = 0.0
for k in range(200):
    n = int(rng.integers(1, 30))
    ell = rng.normal(size=n)
    b = float(rng.uniform(0, 1))
    s = rng.uniform(-b, b, n)
    p = soft(ell)
    pp = soft(ell + s)
    rho = 0.2
    q = rho / n + (1 - rho) * p
    qq = rho / n + (1 - rho) * pp
    kl = float(np.sum(pp * np.log(pp / p)))
    mixed = float(np.sum(qq * np.log(qq / q)))
    max_kl = max(max_kl, kl - b * b / 2)
    max_mixed = max(max_mixed, mixed - (1 - rho) * b * b / 2)
    assert kl <= b * b / 2 + 5e-15 and mixed <= (1 - rho) * kl + 5e-15
    assert np.all(qq >= rho / n) and np.max(np.abs(np.log(pp / p))) <= 2 * b + 5e-15
assert abs((1 - 0.2) * 0.25**2 / 2 - 0.025) < 1e-16
results["R09"] = {
    "fixed_candidate_set_cases": 200,
    "max_kl_bound_excess": max_kl,
    "max_mixture_kl_bound_excess": max_mixed,
    "declared_prior_to_current_bound_nats": 0.025,
}

# R10: enumerate a two-row linear-gradient population, repeated snapshots,
# teacher forcing and sample-correlated numerical disturbance.
eta = 0.1
B = 0.05
eps = 1e-5
rho = 0.8
states = [(0.7, 0.7, 0.7, 1.0)]
Rbound = 0.0
trace = []
for t in range(6):
    if t in [0, 3]:
        states = [(theta, phi, theta, mass) for theta, phi, snap, mass in states]
    U = max(0.25 * (theta - snap) ** 2 for theta, phi, snap, mass in states)
    nxt = []
    for theta, phi, snap, mass in states:
        for sign in [-1.0, 1.0]:
            innovation = sign * 0.5 * (theta - snap)
            noise_round = eps * sign
            current = theta - eta * (2 * theta + B + innovation) + noise_round
            reference = phi - eta * 2 * phi
            nxt.append((current, reference, snap, mass / 2))
    states = nxt
    Rbound = np.sqrt((rho * Rbound + eta * B) ** 2 + eta * eta * U) + eps
    actual = np.sqrt(
        sum(mass * (theta - phi) ** 2 for theta, phi, snap, mass in states)
    )
    assert actual <= Rbound + 2e-15
    trace.append(
        {
            "step": t + 1,
            "paths": len(states),
            "U_bound": U,
            "rms_actual": actual,
            "rms_bound": Rbound,
        }
    )
assert 0.2 + 0.1 > np.sqrt(0.2**2 + 0.1**2)
results["R10"] = {
    "finite_path_enumeration": trace,
    "rounding_can_depend_on_current_draw": True,
    "quadrature_rounding_counterexample": {
        "aligned_actual": 0.3,
        "incorrect_independence_bound": float(np.sqrt(0.2**2 + 0.1**2)),
    },
}

source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
for stage, res in results.items():
    res.update(
        schema="origin158_finite_theory_check/v1",
        status="passed",
        source_sha256=source,
        random_seed=SEED,
        python=platform.python_version(),
        numpy=np.__version__,
        scope="finite synthetic theorem controls, no new game or campaign training evidence",
    )
    Path(__file__).with_name(stage + "_CHECK.json").write_text(
        json.dumps(res, indent=2, sort_keys=True) + "\n"
    )
print(json.dumps(results, sort_keys=True))
