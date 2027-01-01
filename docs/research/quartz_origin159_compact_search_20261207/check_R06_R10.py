#!/usr/bin/env python3
"""Origin159 finite and symbolic checks for theory stages R06-R10."""

import hashlib
import json
import math
import random
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp

D = Path(__file__).resolve().parent
RUN158 = D.parents[3] / "quartz_origin158_variance_reuse_run_20261206"


def save(name, value):
    (D / f"{name}_CHECK.json").write_text(
        json.dumps(value, indent=1, sort_keys=True) + "\n"
    )
    print(name, "PASS" if value["pass"] else "FAIL", flush=True)


# ---------------- R06: exact active-union compaction ----------------
def softmax_rows(h, w_rows):
    z = [sum(hj * wj for hj, wj in zip(h, row)) for row in w_rows]
    mx = max(z)
    e = [math.exp(v - mx) for v in z]
    s = sum(e)
    return [v / s for v in e]


def train(rows, W0, A, d, T, eta, m, seed, union=None, decay=0.0):
    """Origin158-style fixed-feature masked-CE SGD, row order and reductions preserved."""
    active = list(range(A)) if union is None else union
    index = {a: k for k, a in enumerate(active)}
    W = [list(W0[a]) for a in active]
    rng = random.Random(seed)
    g2_trace = []
    for _ in range(T):
        G = [[0.0] * d for _ in active]
        for _ in range(m):
            i = rng.randrange(len(rows))
            h, legal, y, mass = rows[i]
            p = softmax_rows(h, [W[index[a]] for a in legal])
            c = [mass * pk - yk for pk, yk in zip(p, y)]
            for k, a in enumerate(legal):
                for j in range(d):
                    G[index[a]][j] += c[k] * h[j] / m
        g2 = 0.0
        for row in G:
            for v in row:
                g2 += v * v
        g2_trace.append(g2)
        for r in range(len(active)):
            for j in range(d):
                W[r][j] -= eta * (G[r][j] + decay * W[r][j])
    full = [list(W0[a]) for a in range(A)]
    for a, k in index.items():
        full[a] = W[k]
    return full, g2_trace


def r06():
    rnd = random.Random(1595206)
    exact, trials, trace_equal = 0, 300, 0
    decay_mismatch = None
    sizes = []
    for t in range(trials):
        A, d, n = rnd.randint(8, 40), rnd.randint(2, 6), rnd.randint(3, 8)
        W0 = [[rnd.gauss(0, 0.3) for _ in range(d)] for _ in range(A)]
        rows = []
        for _ in range(n):
            legal = sorted(rnd.sample(range(A), rnd.randint(1, min(6, A))))
            raw = [rnd.random() for _ in legal]
            mass = sum(raw)
            rows.append(([rnd.gauss(0, 1) for _ in range(d)], legal, raw, mass))
        union = sorted({a for _, legal, _, _ in rows for a in legal})
        sizes.append(len(union) / A)
        args = (rows, W0, A, d, 25, 0.05, rnd.randint(1, 3), t)
        full, tf = train(*args)
        comp, tc = train(*args, union=union)
        same = all(
            struct_bits(a) == struct_bits(b)
            for ra, rb in zip(full, comp)
            for a, b in zip(ra, rb)
        )
        exact += same
        trace_equal += tf == tc
        if decay_mismatch is None and len(union) < A:
            fd, _ = train(*args, decay=0.01)
            cd, _ = train(*args, union=union, decay=0.01)
            inactive = [a for a in range(A) if a not in union]
            decay_mismatch = dict(
                inactive_rows=len(inactive),
                max_abs_difference=max(
                    abs(fd[a][j] - cd[a][j]) for a in inactive for j in range(d)
                ),
            )
    chess = dict(
        actions=4672,
        union_seed1585101=199,
        chess960_union=180,
        dense_update_reduction_chess=4672 / 199,
        dense_update_reduction_chess960=4672 / 180,
    )
    ok = (
        exact == trials
        and trace_equal == trials
        and decay_mismatch["max_abs_difference"] > 0
    )
    save(
        "R06",
        {
            "stage": "R06",
            "pass": ok,
            "random_instances": trials,
            "bitwise_equal_final_weights": exact,
            "gradient_norm_traces_equal": trace_equal,
            "mean_union_fraction": float(np.mean(sizes)),
            "weight_decay_counterexample": decay_mismatch,
            "origin158_observed_union": chess,
        },
    )


def struct_bits(x):
    return np.float64(x).view(np.uint64).item()


# ---------------- R07: path sensitivity versus initial-gradient rule ----------------
def r07():
    rnd = np.random.default_rng(1595207)
    found = None
    for _ in range(200000):

        def spd():
            q = rnd.integers(-3, 4, size=(2, 2))
            return q @ q.T + np.eye(2, dtype=int)

        Am, Bm = spd(), spd()
        a, b, r, th0 = (rnd.integers(-3, 4, size=2) for _ in range(4))
        gF, gM, gR = Am @ (th0 - a), Bm @ (th0 - b), th0 - r
        br = float((gF - gR) @ (gM - gF))
        jp = float((a - r) @ np.linalg.solve(Am, Bm @ (b - a)))
        if br < -1 and jp > 1:
            found = (Am, Bm, a, b, r, th0)
            break
    Am, Bm, a, b, r, th0 = (
        sp.Matrix(x.tolist()) if x.ndim == 2 else sp.Matrix(x.tolist()) for x in found
    )
    al = sp.symbols("alpha")
    gF, gM, gR = Am * (th0 - a), Bm * (th0 - b), th0 - r
    E = ((1 - al) * gF + al * gM - gR).T * ((1 - al) * gF + al * gM - gR)
    dE0 = sp.diff(E[0], al).subs(al, 0)
    star = ((1 - al) * Am + al * Bm).inv() * ((1 - al) * Am * a + al * Bm * b)
    J = sp.Rational(1, 2) * ((star - r).T * (star - r))[0]
    dJ0 = sp.simplify(sp.diff(J, al).subs(al, 0))
    A_r = ((gM - gF).T * (gM - gF))[0]
    b_r = ((gF - gR).T * (gM - gF))[0]
    alpha158 = sp.Min(1, sp.Max(0, -b_r / A_r))
    J_at = sp.nsimplify(J.subs(al, alpha158))
    # finite SGD horizon: tangent recursion equals symbolic derivative of the unrolled path
    eta, T = sp.Rational(1, 20), 6
    th = th0
    S = sp.zeros(2, 1)
    H = (1 - al) * Am + al * Bm
    for _ in range(T):
        grad = (1 - al) * Am * (th - a) + al * Bm * (th - b)
        dg = Bm * (th - b) - Am * (th - a)
        S = (sp.eye(2) - eta * H) * S - eta * dg
        th = th - eta * grad
    exact_derivative = th.diff(al)
    recursion_residual = sp.simplify(exact_derivative - S)
    JT = sp.Rational(1, 2) * ((th - r).T * (th - r))[0]
    JT0, JTa = JT.subs(al, 0), JT.subs(al, alpha158)
    x = sp.symbols("x")
    hermite_weight = sp.maximum(x**2 * (1 - x) ** 2 / 24, x, sp.Interval(0, 1))
    ok = (
        dE0 < 0
        and dJ0 > 0
        and recursion_residual == sp.zeros(2, 1)
        and J_at > J.subs(al, 0)
        and hermite_weight == sp.Rational(1, 384)
    )
    save(
        "R07",
        {
            "stage": "R07",
            "pass": bool(ok),
            "instance": dict(
                A=str(Am.tolist()),
                B=str(Bm.tolist()),
                a=str(list(a)),
                b=str(list(b)),
                r=str(list(r)),
                theta0=str(list(th0)),
            ),
            "initial_gradient_rule": dict(
                dE_dalpha_at_0=str(dE0),
                A_r=str(A_r),
                b_r=str(b_r),
                alpha158=str(alpha158),
            ),
            "long_run_calibration": dict(
                dJ_dalpha_at_0=str(dJ0), J0=str(J.subs(al, 0)), J_at_alpha158=str(J_at)
            ),
            "finite_horizon": dict(
                eta=str(eta),
                steps=T,
                tangent_recursion_residual=str(list(recursion_residual)),
                J_T_at_0=str(sp.nsimplify(JT0)),
                J_T_at_alpha158=str(sp.nsimplify(JTa)),
                J_T_increases=bool(JTa > JT0),
            ),
            "hermite_error_weight_max_on_unit_interval": str(hermite_weight),
        },
    )


# ---------------- R08: regret transfer bound ----------------
def r08():
    rng = np.random.default_rng(1595208)
    worst_pointwise, worst_cs = -1.0, -1.0
    for _ in range(2000):
        n, k = 64, rng.integers(2, 30)
        q = rng.uniform(-1, 1, size=(n, k))
        qstar, qmin = q.max(1), q.min(1)
        a_s = rng.integers(0, k, size=n)
        a_b = np.where(rng.random(n) < rng.random(), a_s, rng.integers(0, k, size=n))
        r_s, r_b = qstar - q[np.arange(n), a_s], qstar - q[np.arange(n), a_b]
        dq, dis = qstar - qmin, (a_s != a_b)
        worst_pointwise = max(worst_pointwise, float(np.max(r_s - r_b - dq * dis)))
        lhs = float(np.mean(r_s - r_b))
        rhs = math.sqrt(float(np.mean(dq**2)) * float(np.mean(dis)))
        worst_cs = max(worst_cs, lhs - rhs)
    ok = worst_pointwise <= 1e-12 and worst_cs <= 1e-12
    save(
        "R08",
        {
            "stage": "R08",
            "pass": bool(ok),
            "trials": 2000,
            "max_pointwise_excess": worst_pointwise,
            "max_cauchy_schwarz_excess": worst_cs,
            "bound": "mean(r_s-r_b) <= mean(dq*1[a_s!=a_b]) <= sqrt(mean(dq^2) P(disagree))",
        },
    )


# ---------------- R09: drift bound and event identity ----------------
def r09():
    rng = np.random.default_rng(1595209)
    rho, b = 0.2, 0.25
    worst = -1.0
    for _ in range(50000):
        K = rng.integers(2, 30)
        ell = rng.normal(0, 1, K)
        s = rng.uniform(-b, b, K)
        mix = lambda v: (
            rho / K + (1 - rho) * np.exp(v - v.max()) / np.exp(v - v.max()).sum()
        )
        q, qp = mix(ell), mix(ell + s)
        worst = max(worst, float(np.sum(qp * np.log(qp / q))) - (1 - rho) * b * b / 2)
    two = np.array([0.0, 0.0])
    sw = np.array([0.5, -0.5])
    mix2 = lambda v: rho / 2 + (1 - rho) * np.exp(v) / np.exp(v).sum()
    replacement_kl = float(np.sum(mix2(two + sw) * np.log(mix2(two + sw) / mix2(two))))

    def event_id(event):
        canonical = dict(event)
        canonical["components"] = sorted(set(canonical["components"]))
        return hashlib.sha256(
            json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    e1 = dict(
        origin=159,
        namespace="decision",
        unit="typed_regret_difference",
        consumer="N159-R01",
        comparison="w8_vs_w32_student",
        resource="equal_logical_iterations_N128",
        workload="test256x23",
        components=["sha:b", "sha:a", "sha:a"],
    )
    e2 = dict(reversed(list(e1.items())))
    e2["components"] = ["sha:a", "sha:b"]
    e3 = dict(e1, resource="equal_search_cpu")
    ok = (
        worst <= 1e-12
        and replacement_kl > (1 - rho) * b * b / 2
        and event_id(e1) == event_id(e2) != event_id(e3)
    )
    save(
        "R09",
        {
            "stage": "R09",
            "pass": bool(ok),
            "trials": 50000,
            "max_kl_excess": worst,
            "bound": (1 - rho) * b * b / 2,
            "replacement_increment_example_kl": replacement_kl,
            "event_id_order_invariant": event_id(e1) == event_id(e2),
            "event_id_resource_sensitive": event_id(e1) != event_id(e3),
        },
    )


# ---------------- R10: regime prediction from cost terms (Origin158 data) ----------------
def r10():
    v = json.loads((RUN158 / "learning158/ROOT_ITERATIONS158.json").read_text())
    table = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    rows = []
    for e in v["by_lane_consumer_horizon"]:
        metrics = e["native_search_metrics"]
        init, budget = (
            metrics["initialization_cpu_ns"]["median"],
            metrics["cpu_budget_ns"]["median"],
        )
        if budget is None or init is None:
            continue
        predicted = init >= budget
        actual = e["zero_iteration_fraction"] >= 0.5
        table[("t" if predicted == actual else "f") + ("p" if predicted else "n")] += 1
        rows.append(
            dict(
                lane=e["lane"],
                consumer=e["consumer"],
                horizon=e["horizon"],
                init_median_ns=init,
                budget_ns=budget,
                ratio=init / budget,
                zero_fraction=e["zero_iteration_fraction"],
            )
        )
    ratio = np.array([r["ratio"] for r in rows])
    zero = np.array([r["zero_fraction"] for r in rows])
    order = np.argsort(ratio)
    rank_corr = float(
        np.corrcoef(np.argsort(order), np.argsort(np.argsort(zero)))[0, 1]
    )
    accuracy = (table["tp"] + table["tn"]) / max(1, sum(table.values()))
    ok = accuracy >= 0.8
    save(
        "R10",
        {
            "stage": "R10",
            "pass": bool(ok),
            "cells": len(rows),
            "confusion": table,
            "accuracy": accuracy,
            "spearman_init_over_budget_vs_zero_fraction": rank_corr,
            "rule": "predict zero-iteration regime iff median initialization CPU >= CPU budget",
            "source": "Origin158 ROOT_ITERATIONS158.json (post-run descriptive accounting)",
            "largest_ratio_cells": sorted(rows, key=lambda r: -r["ratio"])[:5],
        },
    )


if __name__ == "__main__":
    for stage in (r06, r07, r08, r09, r10):
        stage()
