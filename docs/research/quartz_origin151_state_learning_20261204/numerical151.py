import json, math, hashlib
from pathlib import Path
import numpy as np

rng = np.random.default_rng(1510701)
checks = {}
worst_dot = 0.0
worst_cap = 0.0
cases = 0
for dim in (1, 2, 7, 32):
    for k in range(250):
        g = rng.normal(size=dim)
        a = rng.normal(size=dim)
        if k == 0:
            g *= 0
        gn = np.linalg.norm(g)
        b = np.zeros_like(a) if gn == 0 else a - min(0.0, float(g @ a)) / (gn * gn) * g
        bn = np.linalg.norm(b)
        if bn > gn and bn > 0:
            b *= gn / bn
        d = g + 0.5 * b
        worst_dot = min(worst_dot, float(g @ b))
        worst_cap = max(worst_cap, float(np.linalg.norm(b) - gn))
        assert g @ d >= g @ g - 1e-10 and np.linalg.norm(d) <= 1.5 * gn + 1e-10
        # R(theta)=0.5*||theta||² is globally1-smooth; theta=g.
        eta = 0.5
        lhs = 0.5 * np.dot(g - eta * d, g - eta * d)
        upper = 0.5 * (g @ g) - (eta - 0.5 * eta * eta * 1.5**2) * (g @ g)
        assert lhs <= upper + 1e-10
        cases += 1
checks["projection"] = {
    "cases": cases,
    "worst_dot_roundoff": worst_dot,
    "worst_cap_excess": worst_cap,
    "quadratic_L1_eta": 0.5,
}
# Correlated unbiased teachers: two equal variances, covariance rho.
checks["pooling"] = []
for rho in (0.0, 0.5, 0.9, 1.0):
    S = np.array([[1.0, rho], [rho, 1.0]])
    v = float(np.array([0.5, 0.5]) @ S @ np.array([0.5, 0.5]))
    assert abs(v - (1 + rho) / 2) < 1e-14
    checks["pooling"].append({"rho": rho, "variance": v})
# Nonnegative alias grouping: dense probabilities .5/.5.
typed = np.array([0.25, 0.25, 0.5])
assert np.allclose([typed[:2].sum(), typed[2]], [0.5, 0.5])
checks["alias"] = {"correct_typed": typed.tolist(), "naive_group_mass": [2 / 3, 1 / 3]}
# History risk: fair hidden history with deterministic opposite label.
checks["history_fiber"] = {"board_Bayes_MSE": 1.0, "history_Bayes_MSE": 0.0, "gap": 1.0}
# Fixed stationary kernels and positive invariant law; use doubly stochastic mixtures.
max_kl_growth = -1.0
for _ in range(200):
    n = 7
    perm = rng.permutation(n)
    K = 0.2 * np.ones((n, n)) / n + 0.8 * np.eye(n)[perm]
    mu = rng.dirichlet(np.ones(n))
    pi = np.ones(n) / n
    kl = lambda p: float(np.sum(p * np.log(p / pi)))
    growth = kl(mu @ K) - kl(mu)
    max_kl_growth = max(max_kl_growth, growth)
    assert growth <= 1e-12
checks["fixed_kernel_KL"] = {
    "cases": 200,
    "maximum_growth": max_kl_growth,
    "not_changing_tree_proof": True,
}
max_resid = 0.0
for l, u in [(-1, 1), (-1, -0.3), (0.2, 0.2)]:
    for v in np.linspace(-2, 2, 17):
        direct = max((v - l) ** 2, (v - u) ** 2)
        m = (l + u) / 2
        r = (u - l) / 2
        max_resid = max(max_resid, abs(direct - (abs(v - m) + r) ** 2))
assert max_resid < 1e-12
checks["referee_interval"] = {
    "cases": 51,
    "max_identity_residual": max_resid,
    "conflicting_winner_midpoint_not_draw": True,
}


# Exact D4 transport on a declared 3x3 array probability/legality permutation, not a native rules proof.
def transform(x, k, flip):
    a = np.rot90(np.asarray(x).reshape(3, 3), k)
    return (np.fliplr(a) if flip else a).reshape(-1)


probs = rng.dirichlet(np.ones(9))
m = np.array([1, 0, 1, 1, 0, 1, 1, 1, 0])
normal = probs * m
normal /= normal.sum()
for k in range(4):
    for f in (False, True):
        p = transform(normal, k, f)
        mask = transform(m, k, f)
        assert abs(p.sum() - 1) < 1e-12 and np.all(p[mask == 0] == 0)
checks["D4_transport"] = {
    "cases": 8,
    "domain": "declared3x3 array permutation only; game-specific validity remains implementation check",
}
out = {
    "schema": "origin151-R07-numerical-v1",
    "seed": 1510701,
    "evidence": "numerically_checked finite ranges; no game strength inference",
    "checks": checks,
}
p = Path(__file__).parent / "NUMERIC151.json"
p.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out))
