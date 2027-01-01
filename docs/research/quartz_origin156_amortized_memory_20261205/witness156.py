"""Small exact/analytic witnesses for Origin156 literature candidates.
These are constructed witnesses, not Quartz performance measurements or training.
Run: python origin156_build/literature_agent/witness156.py
"""

import json
import math
from fractions import Fraction as F
from pathlib import Path


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def projection(a, b):
    n = dot(b, b)
    return [x - dot(a, b) * y / n for x, y in zip(a, b)] if n else list(a)


def run():
    out = {}
    b, l, c, i = F(9), F(3), F(1, 2), F(1)
    out["binding"] = {
        "threshold_N": str(b / (l - c)),
        "N3_old": str(3 * (l + i)),
        "N3_bound": str(b + 3 * (i + c)),
        "N4_old": str(4 * (l + i)),
        "N4_bound": str(b + 4 * (i + c)),
    }
    assert 3 * (l + i) < b + 3 * (i + c) and 4 * (l + i) > b + 4 * (i + c)
    assert 12 * 8 + 8 + 8 + 1 == 14 * 7 + 7 + 7 + 1 == 113

    def pair_trace(pairs):
        q = F(0)
        for a, b in pairs:
            q = F(1, 2) * q + F(1, 2) * a * b
            assert abs(q) <= 1
        return q

    qa = pair_trace([(1, 1), (-1, -1)])
    qb = pair_trace([(1, -1), (-1, 1)])
    assert qa == F(3, 4) and qb == F(-3, 4)
    out["pair_trace"] = {
        "params_static": 113,
        "params_temporal": 113,
        "same_unweighted_marginal_means": True,
        "q_same_sign": str(qa),
        "q_opposite_sign": str(qb),
        "interpretation": "This witness distinguishes pair history at equal current features and unweighted past coordinate means; it does not establish dominance over arbitrary scalar trace models.",
    }
    aux = [F(-1), F(0)]
    normals = [[F(1), F(1)], [F(1), F(-1)]]
    naive = [projection(aux, n) for n in normals]
    expected = [(naive[0][k] + naive[1][k]) / 2 for k in range(2)]
    past = projection(aux, [F(1), F(0)])
    assert expected == [F(-1, 2), F(0)] and past == [F(0), F(0)]
    out["ema_projection"] = {
        "mean_stochastic_normal": [1, 0],
        "mean_projection": [str(v) for v in expected],
        "projection_with_exact_past_normal": [str(v) for v in past],
        "lambda3_mean_direction": [str(F(1) + 3 * expected[0]), str(3 * expected[1])],
        "interpretation": "Finite two-point nonlinear projection bias; not a convergence or real-training result. A finite serialized guard still determines acceptance.",
    }
    gamma, H = F(1, 2), 4
    diag = sum(gamma**k for k in range(H) if k % 2 == 0)
    off = sum(gamma**k for k in range(H) if k % 2)
    exact_diag = 1 / (1 - gamma**2)
    exact_off = gamma / (1 - gamma**2)
    error = (exact_diag - diag) + (exact_off - off)
    bound = gamma**H / (1 - gamma)
    assert error == bound == F(1, 8)
    out["successor"] = {
        "T": [[0, 1], [1, 0]],
        "gamma": str(gamma),
        "H": H,
        "finite_first_row": [str(diag), str(off)],
        "infinite_first_row": [str(exact_diag), str(exact_off)],
        "row_absolute_tail": str(error),
        "tail_bound": str(bound),
        "interpretation": "Exact truncation witness under a known transition model, not learned-demand calibration.",
    }
    lam, threshold = F(1, 2), F(3, 4)
    earliest = next(r for r in range(10) if 1 - lam**r >= threshold)
    assert earliest == 2
    out["cooldown"] = {
        "lambda": str(lam),
        "activation_threshold": str(threshold),
        "earliest_post_reset_tick": earliest,
        "inhibition": [str(lam**r) for r in range(4)],
        "interpretation": "At r=0 the trace is reset to one; current eligibility is checked before the next decay.",
    }
    alpha, kappa, beta = F(1, 5), F(3, 10), F(1, 10)
    corners = []
    for u in [F(0), F(1)]:
        for v in [F(0), F(1)]:
            for d in [F(0), F(1)]:
                up = (1 - alpha - kappa) * u + alpha * v + kappa * d
                vp = beta * u + (1 - beta) * v
                assert 0 <= up <= 1 and 0 <= vp <= 1
                corners.append([str(up), str(vp)])
    rho = (1.4 + math.sqrt(0.24)) / 2
    assert rho < 1
    out["coupled"] = {
        "params": [str(alpha), str(kappa), str(beta)],
        "corner_outputs": corners,
        "spectral_radius_numeric": rho,
        "interpretation": "Corner checks support the derived affine invariant-box proof; no memory-capacity result is asserted.",
    }
    n, d = 4, 3
    before = n * n * d
    with_sink = (n + 1) * (n + 1) * d
    assert with_sink > before
    out["sink"] = {
        "dense_QK_multiplications_without_sink": before,
        "with_sink": with_sink,
        "interpretation": "A dense sink token alone does not skip computation; actual conditional kernels need separate accounting.",
    }
    beta_norm = 0.1
    w_norm = 5.0
    s = [1.0, 2.0]
    s_norm = math.sqrt(dot(s, s))
    p = [beta_norm * w_norm * x / s_norm for x in s]
    norm = math.sqrt(dot(p, p))
    assert math.isclose(norm, 0.5)
    out["plastic"] = {
        "nonzero_rescaled_norm": norm,
        "target_norm": beta_norm * w_norm,
        "zero_branch": [0.0, 0.0],
        "interpretation": "Algebraic normalization, not stability or predictive-utility guarantee.",
    }
    a = F(0)
    states = []
    for event in [1, 1, 0, 0, 1]:
        a = F(3, 4) * a + F(1, 4) * event
        assert 0 <= a <= 1
        states.append(str(a))
    out["event_threshold"] = {
        "rho": "3/4",
        "normalized_events": [1, 1, 0, 0, 1],
        "states": states,
        "interpretation": "Dimensionless query-clock adaptation; not a biological-time LSNN simulation.",
    }
    Hrows = [[F(1), F(2)], [F(3), F(-1)]]
    W = [F(2), F(-3)]
    bias = F(1, 2)
    direct = [dot(h, W) + bias for h in Hrows]
    copied = [dot(list(h), list(W)) + bias for h in Hrows]
    assert direct == copied
    out["head_reuse"] = {
        "logits": [str(x) for x in direct],
        "exact_frozen_H_copy_equal": True,
        "interpretation": "Conditional exact-arithmetic witness only; native float32 serialization and stale-trunk invalidation require implementation checks.",
    }
    return {
        "schema": "quartz-origin156-literature-witness-v1",
        "status": "numerically checked constructed witnesses",
        "production_performance_claim": False,
        "witnesses": out,
    }


if __name__ == "__main__":
    result = run()
    target = Path(__file__).with_name("WITNESSES156.json")
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "witness_count": len(result["witnesses"]),
                "output": str(target),
            }
        )
    )
