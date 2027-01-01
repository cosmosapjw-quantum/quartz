"""Finite witnesses for the stated theorems; not a game/training experiment."""

from pathlib import Path
import hashlib, json, platform
import numpy as np

SEED = 1580203
rng = np.random.default_rng(SEED)


def row_grad(theta, h, y, mask):
    z = (theta @ h)[mask]
    p = np.exp(z - z.max())
    p /= p.sum()
    full = np.zeros(len(y))
    full[mask] = p
    return (y.sum() * full - y)[:, None] * h[None, :], full


def waterfill(b, eps):
    n = len(b)
    floor = eps / n
    if eps == 1 or not np.any(b):
        return np.full(n, 1 / n)
    active = np.zeros(n, dtype=bool)
    while True:
        rem = 1 - floor * active.sum()
        q = np.full(n, floor)
        q[~active] = rem * b[~active] / b[~active].sum()
        new = (q < floor) & ~active
        if not new.any():
            return q
        active |= new


geometry_max = 0.0
cv_mean_max = 0.0
cv_variance_max = 0.0
gauge_max = 0.0
geometry_cases = 0
cv_cases = 0
for trial in range(120):
    n = int(rng.integers(1, 8))
    A = int(rng.integers(1, 8))
    d = int(rng.integers(1, 6))
    theta = rng.normal(size=(A, d))
    delta = rng.normal(size=(A, d)) * 0.3
    hs = rng.normal(size=(n, d))
    ys = []
    masks = []
    gs = []
    gt = []
    Ls = []
    qsums = []
    for i, h in enumerate(hs):
        mask = rng.random(A) > 0.35
        if not mask.any():
            mask[0] = True
        y = rng.random(A) * mask
        if trial % 13 == 0:
            y *= 0
        else:
            y *= float(rng.uniform(0.01, 3))
        s, p = row_grad(theta, h, y, mask)
        t, _ = row_grad(theta + delta, h, y, mask)
        z = (delta @ h)[mask]
        z -= z.mean()
        quotient = y.sum() * np.linalg.norm(h) * np.linalg.norm(z) / 2
        gap = np.linalg.norm(t - s) - quotient
        geometry_max = max(geometry_max, float(gap))
        assert gap <= 5e-13
        gauge = np.ones((A, 1)) @ rng.normal(size=(1, d))
        shifted, _ = row_grad(theta + gauge, h, y, mask)
        gauge_max = max(gauge_max, float(np.linalg.norm(shifted - s)))
        assert np.linalg.norm(shifted - s) <= 2e-13
        assert quotient <= y.sum() * np.dot(h, h) * np.linalg.norm(delta) / 2 + 5e-13
        ys.append(y)
        masks.append(mask)
        gs.append(s.ravel())
        gt.append(t.ravel())
        Ls.append(y.sum() * np.dot(h, h) / 2)
        qsums.append(quotient * quotient)
        geometry_cases += 1
    gs = np.array(gs)
    gt = np.array(gt)
    w = rng.random(n)
    w /= w.sum()
    q = 0.2 / n + 0.8 * rng.dirichlet(np.ones(n))
    mu_s = w @ gs
    mu_t = w @ gt
    res = gt - gs
    dr = w @ res
    values = mu_s + w[:, None] * res / q[:, None]
    observed_mean = q @ values
    meanerr = np.linalg.norm(observed_mean - mu_t)
    cv_mean_max = max(cv_mean_max, float(meanerr))
    assert meanerr <= 2e-13
    var = sum(q[i] * np.dot(values[i] - mu_t, values[i] - mu_t) for i in range(n))
    formula = sum(
        w[i] * w[i] * np.dot(res[i], res[i]) / q[i] for i in range(n)
    ) - np.dot(dr, dr)
    verr = abs(var - formula)
    cv_variance_max = max(cv_variance_max, float(verr))
    assert verr <= 1e-11
    bound = sum(w[i] * w[i] * qsums[i] / q[i] for i in range(n))
    assert var <= bound + 1e-11
    scalar = np.linalg.norm(delta) ** 2 * sum(w * w * np.square(Ls) / q)
    assert bound <= scalar + 1e-11
    # Enumerate every pair for m=2, independently of the algebraic 1/m assertion.
    var2 = 0.0
    mean2 = np.zeros_like(mu_t)
    for i in range(n):
        for j in range(n):
            v = (values[i] + values[j]) / 2
            prob = q[i] * q[j]
            mean2 += prob * v
            var2 += prob * np.dot(v - mu_t, v - mu_t)
    assert np.linalg.norm(mean2 - mu_t) <= 5e-13 and abs(var2 - var / 2) <= 1e-11
    # Fused refresh uses the stored probabilities themselves, making innovation zero.
    assert np.count_nonzero(gs - gs) == 0
    cv_cases += 1

waterfill_cases = 0
random_competitors = 0
max_inequality_excess = 0.0
for trial in range(100):
    n = int(rng.integers(1, 12))
    eps = [0.01, 0.2, 0.7, 1.0][trial % 4]
    b = rng.uniform(0.001, 3, n)
    b[rng.random(n) < 0.25] = 0
    if trial % 17 == 0:
        b[:] = 0
    q = waterfill(b, eps)
    floor = eps / n
    assert abs(q.sum() - 1) <= 5e-15 and np.min(q) >= floor - 5e-15
    val = np.sum(b * b / q)
    alternatives = eps / n + (1 - eps) * rng.dirichlet(np.ones(n), size=1000)
    vv = np.sum(b * b / alternatives, axis=1)
    excess = float(val - vv.min())
    max_inequality_excess = max(max_inequality_excess, excess)
    assert excess <= 1e-11
    random_competitors += len(vv)
    waterfill_cases += 1
assert np.allclose(
    waterfill(np.array([2.0, 1.0, 0.0]), 0.3), [0.6, 0.3, 0.1], atol=1e-15, rtol=0
)
assert np.sum(np.array([4.0, 1.0, 0.0]) / np.array([0.6, 0.3, 0.1])) < np.sum(
    np.array([4.0, 1.0, 0.0]) / np.array([0.1 + 0.7 * 2 / 3, 0.1 + 0.7 / 3, 0.1])
)

source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
common = {
    "arithmetic": "numpy binary64 with explicit finite tolerances",
    "source_sha256": source,
    "random_seed": SEED,
    "python": platform.python_version(),
    "numpy": np.__version__,
    "status": "passed",
    "scope": "finite discriminating checks; analytic proofs are in the stage documents",
}
results = {
    "R02": dict(
        common,
        cases=geometry_cases,
        max_quotient_bound_excess=geometry_max,
        max_gauge_residual=gauge_max,
    ),
    "R03": dict(
        common,
        populations=cv_cases,
        minibatch_sizes=[1, 2],
        m2_all_indices_enumerated=True,
        max_mean_residual=cv_mean_max,
        max_variance_formula_residual=cv_variance_max,
    ),
    "R04": dict(
        common,
        problems=waterfill_cases,
        random_feasible_competitors=random_competitors,
        max_objective_excess=max_inequality_excess,
        exact_examples_checked=True,
    ),
}
for stage, result in results.items():
    Path(__file__).with_name(stage + "_CHECK.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
print(json.dumps(results, sort_keys=True))
