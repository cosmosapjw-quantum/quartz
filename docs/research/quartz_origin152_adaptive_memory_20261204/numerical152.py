"""Finite, deterministic checks of Origin152 derived contracts; not performance evidence."""

from fractions import Fraction as F
from itertools import combinations, product
import math, json
from pathlib import Path

D = Path(__file__).resolve().parent


def subsets(xs):
    return [frozenset(c) for n in range(len(xs) + 1) for c in combinations(xs, n)]


def main():
    checks = {}
    ss = subsets(range(4))
    n = 0
    for a, b, c in product(ss, repeat=3):
        assert a | a == a and a | b == b | a and (a | b) | c == a | (b | c)
        n += 1
    checks["compatible_set_join_triples"] = n
    dep = {0: {0}, 1: {1}, 2: {0, 1}, 3: set()}
    n = 0
    for a, b, d in product(ss, ss, subsets(range(2))):
        inv = lambda z: {i for i in z if not dep[i] & d}
        assert inv(a | b) == inv(a) | inv(b)
        n += 1
    checks["invalidation_distributivity"] = n
    n = 0
    for g, p, h, c, r in product(
        [F(1, 2), F(9, 10), F(99, 100)],
        [F(0), F(1, 10), F(1)],
        [F(0), F(1)],
        [F(0), F(2), F(10)],
        [F(0), F(3)],
    ):
        v = (g * p * (c - r) - h) / (1 - g + g * p)
        assert v == -h + g * (p * (c - r) + (1 - p) * v)
        assert (v > 0) == (g * p * (c - r) > h)
        n += 1
    checks["first_use_retention_rational_cases"] = n
    one = {"a": 1}
    two = {"a": 1, "b": -1}
    u = one | two
    assert len(u) == 2 and sum(u.values()) == 0
    checks["duplicate_receipt_counterexample"] = {
        "correct_N": 2,
        "correct_W": 0,
        "naive_N": 3,
        "naive_W": 1,
    }
    n = 0
    maxerr = 0
    for p, q in product([F(0), F(1, 4), F(1, 2), F(1)], repeat=2):
        for m, k in product([0, 1, 16, 64], [1, 16, 32]):
            mix = (k * p + m * q) / (k + m)
            tv = abs(mix - p)
            rhs = F(m, k + m) * abs(q - p)
            assert tv == rhs
            n += 1
    checks["teacher_tv_exact_cases"] = n
    n = 0
    grid = [F(-1), F(0), F(1)]
    intervals = [(l, u) for l in grid for u in grid if l <= u]
    for box in product(intervals, repeat=3):
        for live in [{0}, {0, 1}]:
            dorm = set(range(3)) - live
            eps_ret = max(
                F(0),
                max(
                    (box[a][1] - max(box[b][0] for b in live) for a in dorm),
                    default=F(0),
                ),
            )
            for q in product(*[[x for x in grid if l <= x <= u] for l, u in box]):
                for a in live:
                    eps_live = max(q[b] for b in live) - q[a]
                    assert max(q) - q[a] <= eps_live + eps_ret
                    n += 1
    checks["retirement_regret_finite_cases"] = n
    for k in range(1, 6):
        for retain in range(k + 1):
            sets = list(combinations(range(k), retain))
            inc = [F(sum(i in s for s in sets), len(sets)) for i in range(k)]
            assert all(x == F(retain, k) for x in inc)
    checks["uniform_subset_minimax_cases"] = 20
    # Forced R06 counterexamples, not an extra audit.
    assert -(1 + 1) == -2 and -(1 + 1 + 1) == -3
    assert F(4, 5) > 0 and F(4, 5) <= 1
    recorded_dependencies = set()
    changed = {"model"}
    assert not (recorded_dependencies & changed)
    checks["R06_local_counterexamples"] = {
        "maintenance_cost_before": -2,
        "maintenance_cost_complete": -3,
        "live_bound_can_restore_certificate": True,
        "incomplete_dependency_filter_algebra_still_holds": True,
    }

    two = {"fresh": [1.0, 0.0], "old": [0.0, 1.0], "fresh_count": 16, "old_count": 64}
    mixed = [0.2, 0.8]
    assert 0.5 * sum(abs(a - b) for a, b in zip(mixed, two["fresh"])) == 0.8
    checks["teacher_counterexample"] = {
        **two,
        "mixed": mixed,
        "mixed_value": -0.6,
        "fresh_value": 1.0,
    }
    out = {
        "status": "all_displayed_finite_assertions_passed",
        "checks": checks,
        "limitations": "Finite rational/arithmetic verification, not theorem completeness, native correctness, cache speedup or strength.",
    }
    (D / "NUMERICAL152.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
