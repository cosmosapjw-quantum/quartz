"""Exact resource accounting and bounded endpoint-model computation value."""

from fractions import Fraction as F
from itertools import product
from collections import Counter
import math, json


def q(n, w):
    return F(w, n + 2)


def outcomes(n, w):
    z = q(n, w)
    p = (1 + z) / 2
    return [(p, q(n + 1, w + 1)), (1 - p, q(n + 1, w - 1))]


def kg(n, w, other):
    z = q(n, w)
    return sum(p * max(other, y) for p, y in outcomes(n, w)) - max(other, z)


def entropy(p):
    return 0.0 if p <= 0 or p >= 1 else -p * math.log(p) - (1 - p) * math.log1p(-p)


def info(n, w):
    return entropy(float((1 + q(n, w)) / 2)) - sum(
        float(p) * entropy(float((1 + y) / 2)) for p, y in outcomes(n, w)
    )


def check():
    states = [(n, w) for n in range(8) for w in range(-n, n + 1, 2)]
    ct = Counter()
    example = None
    for a, b in product(states, repeat=2):
        vals = [q(*a), q(*b)]
        ga, gb = kg(*a, vals[1]), kg(*b, vals[0])
        ia, ib = info(*a), info(*b)
        assert ga >= 0 and gb >= 0 and ia >= -1e-14 and ib >= -1e-14
        for n, w in (a, b):
            assert sum(p * y for p, y in outcomes(n, w)) == q(n, w)
        if example is None and ga > gb and ia < ib:
            example = dict(a=a, b=b, kg=[str(ga), str(gb)], info=[ia, ib])
        ct["pairs"] += 1
        ct["zero_kg_both"] += ga == gb == 0
        ct["different_strict_order"] += (ga > gb and ia < ib) or (ga < gb and ia > ib)
        for n, w in (a, b):
            for r in range(5):
                lo = F(w - r, n + 2 + r)
                hi = F(w + r, n + 2 + r)
                for k in range(r + 1):
                    for y in range(-k, k + 1, 2):
                        assert lo <= F(w + y, n + 2 + k) <= hi
                        ct["interval_checks"] += 1
    for b in range(1, 9):
        for cost in product((0, 1), repeat=12):
            paid = 1
            v = 0
            for c in cost:
                if paid >= b or v >= 4 * b:
                    break
                paid += c
                v += 1
                assert paid <= b and v <= 4 * b
                ct["prefix_checks"] += 1
            ct["cost_paths"] += 1
    return dict(
        counts=dict(ct),
        info_vs_kg_witness=example,
        scope="exact rational one-step endpoint model, bounded arbitrary binary cost paths, no iid claim about MCTS",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
