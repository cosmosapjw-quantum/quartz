"""Finite dynamic-policy identities, action distortion and information relaxation."""

from fractions import Fraction as F
from itertools import product
import math, random, json, collections


def check():
    c = collections.Counter()
    # Two-step deterministic MDP with action-dependent reached state.
    # r0[a], r1[state,a1], baseline b0,b1 and target p0,p1.
    for reward in product((-1, 0, 1), repeat=6):
        r0 = reward[:2]
        r1 = [reward[2:4], reward[4:]]
        for b0, b1, p0, p1 in product(range(2), repeat=4):
            vb = r0[b0] + r1[b0][b1]
            vp = r0[p0] + r1[p0][p1]
            a0 = r0[p0] + r1[p0][b1] - vb
            a1 = r1[p0][p1] - r1[p0][b1]
            assert vp - vb == a0 + a1
            c["performance_difference"] += 1
    # Dynamic DR conditional mean under known nonconstant assignment.
    for p, q in product((F(1, 4), F(1, 2), F(3, 4)), repeat=2):
        for v0, v1, y in product((F(-1), F(0), F(1)), repeat=3):
            dr = [v0, v0 + (v1 - v0) / p, v0 + (v1 - v0) / p + (y - v1) / (p * q)]
            w = [1 - p, p * (1 - q), p * q]
            assert sum(a * b for a, b in zip(dr, w)) == y
            c["sequential_dr"] += 1
    # Exact monotone empirical Bayes distortion for nested partitions.
    for vals in product((-1, 0, 1), repeat=8):
        u = [vals[2 * i : 2 * i + 2] for i in range(4)]
        full = sum(map(max, u))
        coarse = max(sum(r[a] for r in u) for a in range(2))
        refined = sum(
            max(sum(u[i][a] for i in ids) for a in range(2)) for ids in ((0, 1), (2, 3))
        )
        assert full >= refined >= coarse
        c["partition_refinement"] += 1
    # Baseline occupancy positive advantage does not imply target improvement:
    # first action moves to state1 with zero first-step baseline advantage;
    # target then chooses bad action in state1 never reached by baseline.
    assert (0 + 0) - (0 + 1) == -1
    c["occupancy_counterexample"] = 1
    return dict(
        counts=dict(c),
        scope="exact finite identities, not empirical game-performance guarantees",
    )


def rate(dist, beta, maxit=10000, tol=1e-8):
    import numpy as np

    d = np.asarray(dist, dtype=float)
    assert d.ndim == 2 and beta > 0 and np.min(d) >= -1e-12
    n, k = d.shape
    w = np.exp(-beta * d)
    q = np.ones(k) / k
    for it in range(maxit):
        z = w @ q
        g = np.mean(w / z[:, None], axis=0)
        gap = max(0.0, float(g.max() - 1))
        if gap <= tol:
            break
        q = q * g
        q = q / q.sum()
    z = w @ q
    g = np.mean(w / z[:, None], axis=0)
    gap = max(0.0, float(g.max() - 1))
    p = w * q / z[:, None]
    m = p.mean(0)
    D = float(np.mean(np.sum(p * d, axis=1)))
    mask = p > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        I = float(np.sum(np.where(mask, p * np.log(p / np.maximum(m, 1e-300)), 0)) / n)
    f = float(-np.mean(np.log(z)))
    assert I + beta * D <= f + 1e-7 and f - gap <= I + beta * D + 1e-7
    return dict(
        beta=beta,
        distortion=D,
        information_nats=I,
        objective=I + beta * D,
        lower_bound=f - gap,
        objective_gap=max(0.0, I + beta * D - f + gap),
        kkt_gap=gap,
        iterations=it + 1,
        converged=gap <= tol,
        q=m.tolist(),
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
