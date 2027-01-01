#!/usr/bin/env python3
"""Origin159 finite and symbolic checks for theory stages R01-R05.

Writes R0x_CHECK.json next to this file. Uses SymPy for closed forms, NumPy float32
for IEEE arithmetic checks, and exhaustive integer enumeration for the work gate.
"""

import itertools
import json
import math
import random
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp

D = Path(__file__).resolve().parent
RUN = D.parents[3] / "quartz_origin159_compact_search_run_20261207"


def save(name, value):
    (D / f"{name}_CHECK.json").write_text(
        json.dumps(value, indent=1, sort_keys=True) + "\n"
    )
    print(name, "PASS" if value["pass"] else "FAIL", flush=True)


def r01():
    cs, cp, cf, cfp = sp.symbols("c_s c_phi c_f c_fprime", nonnegative=True)
    total = cs + cp + cf
    ratio = (cs + cp + cfp) / total
    bound = 1 - cf / total
    gap = sp.simplify(ratio - bound)  # = c_fprime / total >= 0
    h, A = sp.symbols("h A", positive=True, integer=True)
    params = 256 * h + h + A * h + A + h + 1
    closed = sp.expand(params - ((258 * h + 1) + A * (h + 1)))
    at32 = sp.expand(params.subs(h, 32) - (8257 + 33 * A))
    summary = json.loads((RUN / "cost_probe159/COST_SUMMARY159.json").read_text())
    probes = {
        k: json.loads((RUN / f"cost_probe159/{k}159/COST_PROBE159.json").read_text())[
            "lanes"
        ]
        for k in ("reference", "transposed")
    }
    lanes = {}
    for lane, row in summary["lanes"].items():
        for kernel in ("reference", "transposed"):
            records = [r for r in probes[kernel][lane]["records"] if r["n"] >= 32]
            evals_per_iteration = sum(r["evaluator_calls"] for r in records) / sum(
                r["iterations"] for r in records
            )
            c_iter = (
                row["c_iter_us"][
                    "reference159" if kernel == "reference" else "transposed159"
                ]
                * 1e3
            )
            share = evals_per_iteration * row[f"forward_ns_{kernel}"] / c_iter
            lanes.setdefault(lane, {})[kernel] = dict(
                evaluations_per_iteration=evals_per_iteration,
                forward_ns_per_call=row[f"forward_ns_{kernel}"],
                c_iter_ns=c_iter,
                forward_share=share,
                equal_cpu_iteration_ceiling=1 / (1 - share),
            )
    fam = {}
    for lane, row in lanes.items():
        f = (
            "chess"
            if lane.startswith("chess")
            else "gomoku"
            if lane.startswith("gomoku") or lane == "rapfi15"
            else "go"
            if lane.startswith("go")
            else {
                "tictactoe": "tictactoe",
                "gravity_connect4": "connect4",
                "hex5": "hex",
            }[lane]
        )
        fam.setdefault(f, []).append(row)
    macro = {
        k: float(
            np.mean(
                [
                    np.mean([r[k]["equal_cpu_iteration_ceiling"] for r in rows])
                    for rows in fam.values()
                ]
            )
        )
        for k in ("reference", "transposed")
    }
    extreme = {
        k: max(r[k]["equal_cpu_iteration_ceiling"] for r in lanes.values())
        for k in ("reference", "transposed")
    }
    ok = gap == cfp / total and closed == 0 and at32 == 0
    save(
        "R01",
        dict(
            stage="R01",
            **{"pass": bool(ok)},
            symbolic=dict(
                ratio_minus_bound=str(gap),
                parameter_closed_form_residual=str(closed),
                h32_formula_residual=str(at32),
            ),
            measured_forward_share=lanes,
            six_family_macro_equal_cpu_iteration_ceiling=macro,
            lane_max_ceiling=extreme,
            source="cost_probe159/COST_SUMMARY159.json (single-run probes; forward time from in-binary Instant profile)",
        ),
    )


def r02():
    rng = np.random.default_rng(1595202)
    bits = rng.integers(0, 2**32, size=2_000_000, dtype=np.uint64).astype(np.uint32)
    a = bits.view(np.float32)
    a = a[np.isfinite(a)]
    plus = (a + np.float32(0.0)).view(np.uint32)
    minus = (a + np.float32(-0.0)).view(np.uint32)
    nonzero = a != 0
    exact_plus = bool(np.all(plus[nonzero] == a.view(np.uint32)[nonzero]))
    exact_minus = bool(np.all(minus[nonzero] == a.view(np.uint32)[nonzero]))
    zeros = np.array([0.0, -0.0], dtype=np.float32)
    zero_cases = [
        [float(x + y), math.copysign(1, float(x + y))] for x in zeros for y in zeros
    ]
    # random folds: full left fold versus nonzero-subsequence fold, float32, with signed zeros
    trials, length = 20000, 256
    w = rng.standard_normal((trials, length)).astype(np.float32) * np.float32(3.0)
    x = rng.standard_normal((trials, length)).astype(np.float32)
    drop = rng.random((trials, length)) < 0.8
    x[drop] = np.float32(0.0)
    negative_zero = drop & (rng.random((trials, length)) < 0.5)
    x[negative_zero] = np.float32(-0.0)
    w[:, ::17] = np.float32(
        0.0
    )  # zero weights on nonzero inputs are kept by both folds
    full = np.full(trials, np.float32(-0.0))
    skip = np.zeros(trials, dtype=np.float32)
    for k in range(length):
        full = full + w[:, k] * x[:, k]
        skip = np.where(x[:, k] != 0, skip + w[:, k] * x[:, k], skip)
    equal = bool(np.all(full == skip))
    bitwise = int(np.sum(full.view(np.uint32) != skip.view(np.uint32)))
    receipt = json.loads((RUN / "kernel_check159/KERNEL_IDENTITY159.json").read_text())
    ok = (
        exact_plus
        and exact_minus
        and equal
        and receipt["all_transposed_equal"]
        and receipt["all_reference_equal"]
    )
    save(
        "R02",
        {
            "stage": "R02",
            "pass": ok,
            "float32_samples": int(a.size),
            "a_plus_pos_zero_bitwise": exact_plus,
            "a_plus_neg_zero_bitwise": exact_minus,
            "signed_zero_sums": zero_cases,
            "fold_trials": trials,
            "fold_length": length,
            "fold_equal_as_reals": equal,
            "fold_bitwise_differences_sign_of_zero_only": bitwise,
            "native_queries_compared": receipt["total_queries"],
            "native_all_transposed_equal": receipt["all_transposed_equal"],
            "native_all_reference_equal": receipt["all_reference_equal"],
        },
    )


def r03():
    # dominance lemma: monotone candidate, equal-N margin, not more expensive -> equal-CPU margin
    rnd = random.Random(1595203)
    violations, cases = 0, 0
    for _ in range(20000):
        grid = sorted(rnd.sample(range(1, 600), 6))
        base = sorted((rnd.random() for _ in grid), reverse=True)  # nonincreasing
        delta = rnd.random() * 0.05
        cand = sorted((min(1.0, b + rnd.random() * delta) for b in base), reverse=True)
        cand = [min(c, b + delta) for c, b in zip(cand, base)]
        for i in range(len(cand) - 1):
            cand[i + 1] = min(cand[i + 1], cand[i])  # enforce monotone candidate
        for i, n32 in enumerate(grid):
            for j in range(i, len(grid)):  # candidate affords >= iterations
                cases += 1
                if cand[j] > base[i] + delta + 1e-15:
                    violations += 1
    counterexample = dict(
        regret_candidate={"32": 0.10, "40": 0.20},
        regret_baseline={"32": 0.10},
        delta=0.01,
        equal_cpu_iterations=dict(candidate=40, baseline=32),
        equal_cpu_regret_difference=0.10,
        conclusion="monotonicity premise is necessary",
    )
    ok = violations == 0
    save(
        "R03",
        {
            "stage": "R03",
            "pass": ok,
            "random_monotone_cases": cases,
            "violations": violations,
            "nonmonotone_counterexample": counterexample,
        },
    )


def r04():
    rng = np.random.default_rng(1595204)
    worst = -1.0
    for _ in range(20000):
        k = rng.integers(2, 12)
        p, q, r = (rng.dirichlet(np.ones(k)) for _ in range(3))
        lam = rng.random()
        tv = lambda u, v: 0.5 * np.abs(u - v).sum()
        lhs = tv(p, (1 - lam) * q + lam * r)
        rhs = (1 - lam) * tv(p, q) + lam * tv(p, r)
        worst = max(worst, lhs - rhs)
    ok = bool(worst <= 1e-12)
    save(
        "R04",
        {
            "stage": "R04",
            "pass": ok,
            "trials": 20000,
            "max_convexity_excess": float(worst),
            "statement": "TV(d_tree,(1-l)d_traj+l d_off) <= (1-l)TV(d_tree,d_traj)+l TV(d_tree,d_off)",
        },
    )


def gate_run(n, m, b, T, requests, anytime=True):
    """Work-credit gate. S: running row-forward saving versus uniform-b; P: projected terminal saving.

    t=0 refreshes (no snapshot exists). For t>0 a requested refresh is granted iff
    P(t)-(n-m) > 0 (terminal certificate) and, when anytime=True, S(t)+(b-n) >= -K with
    K=n-b (overdraft never exceeds the unavoidable initial refresh deficit).
    """
    K = n - b
    S, flags, path = 0, [], []
    for t in range(T):
        P = S + (b - m) * (T - t)
        if t == 0:
            if not P - (n - m) > 0:
                return None
            refresh = True
        else:
            refresh = (
                bool(requests[t])
                and P - (n - m) > 0
                and (not anytime or S + (b - n) >= -K)
            )
        S += b - (n if refresh else m)
        flags.append(refresh)
        path.append(S)
    return flags, path


def r05():
    checked = exhaustive = 0
    failures, efficiency, spacing_violations = [], [], 0
    for n in range(2, 41, 3):
        for m in (1, 2):
            for b in range(m + 1, min(n, 9)):
                K = n - b
                spacing = 1 + max(
                    0, -(-(n - 2 * b + m + 1) // (b - m))
                )  # 1+ceil((n-2b+m+1)/(b-m))
                for T in range(1, 129, 7):
                    frontier = (
                        ((b - m) * T - 1) // (n - m) if (b - m) * T > (n - m) else 0
                    )
                    run = gate_run(n, m, b, T, [1] * T)
                    if run is None:
                        if (b - m) * T > (n - m):
                            failures.append(("infeasible_start", n, m, b, T))
                        continue
                    flags, path = run
                    checked += 1
                    R = sum(flags)
                    steps = [t for t, f in enumerate(flags) if f]
                    if any(y - x < spacing for x, y in zip(steps, steps[1:])):
                        spacing_violations += 1
                    efficiency.append(R / frontier if frontier else 1.0)
                    if R > frontier or path[-1] <= 0 or min(path) < -K:
                        failures.append(
                            ("greedy", n, m, b, T, R, frontier, path[-1], min(path))
                        )
                    if T <= 12:
                        for bits in itertools.product((0, 1), repeat=T):
                            out = gate_run(n, m, b, T, bits)
                            exhaustive += 1
                            if (
                                out is None
                                or out[1][-1] <= 0
                                or min(out[1]) < -K
                                or sum(out[0]) > frontier
                            ):
                                failures.append(("pattern", n, m, b, T, bits))
                                break
    terminal_only = gate_run(32, 1, 4, 96, [1] * 96, anytime=False)
    flags, path = gate_run(32, 1, 4, 96, [1] * 96)
    ok = not failures and spacing_violations == 0
    save(
        "R05",
        {
            "stage": "R05",
            "pass": ok,
            "greedy_geometries": checked,
            "exhaustive_patterns": exhaustive,
            "failures": failures[:5],
            "spacing_violations": spacing_violations,
            "greedy_refreshes_over_frontier": dict(
                min=min(efficiency), mean=float(np.mean(efficiency))
            ),
            "terminal_condition_only_counterexample": dict(
                n=32,
                m=1,
                b=4,
                T=96,
                refresh_steps=[t for t, f in enumerate(terminal_only[0]) if f],
                final_saving=terminal_only[1][-1],
                min_running_saving=min(terminal_only[1]),
                conclusion="the terminal certificate alone front-loads refreshes into consecutive steps",
            ),
            "origin158_geometry": dict(
                n=32,
                m=1,
                b=4,
                T=96,
                refreshes=sum(flags),
                frontier_formula=((4 - 1) * 96 - 1) // 31,
                final_row_saving=path[-1],
                min_running_saving=min(path),
                overdraft_bound=-(32 - 4),
                spacing_lower_bound=1 + (-(-(32 - 8 + 2) // 3)),
                mean_spacing_limit=31 / 3,
                refresh_steps=[t for t, f in enumerate(flags) if f],
            ),
        },
    )


if __name__ == "__main__":
    for stage in (r01, r02, r03, r04, r05):
        stage()
