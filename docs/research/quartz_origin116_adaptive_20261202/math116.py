"""Finite exact checks for two-step KG and paired terminal utility policy."""

from fractions import Fraction as F
from itertools import product
from collections import Counter
import random, json


def q(n, w):
    return F(w, n + 2)


def distribution(n, w, h):
    if h == 0:
        return [(F(1), q(n, w))]
    p = (1 + q(n, w)) / 2
    return [
        (p0 * p1, x)
        for p0, s in ((p, 1), (1 - p, -1))
        for p1, x in distribution(n + 1, w + s, h - 1)
    ]


def kg(n, w, m, h):
    return sum(p * max(m, x) for p, x in distribution(n, w, h)) - max(m, q(n, w))


def kg2(n, w, m):
    a = F(n + 2 + w, 2)
    b = F(n + 2 - w, 2)
    d = (a + b) * (a + b + 1)
    return (
        a * (a + 1) * max(m, q(n + 2, w + 2))
        + 2 * a * b * max(m, q(n + 2, w))
        + b * (b + 1) * max(m, q(n + 2, w - 2))
    ) / d - max(m, q(n, w))


def check():
    c = Counter()
    example = None
    for n, w, n2, w2 in (
        (n, w, m, v)
        for n in range(9)
        for w in range(-n, n + 1, 2)
        for m in range(9)
        for v in range(-m, m + 1, 2)
    ):
        m = q(n2, w2)
        g = kg(n, w, m, 1)
        g2 = kg(n, w, m, 2)
        assert g2 == kg2(n, w, m) and g2 >= g >= 0
        assert sum(p for p, x in distribution(n, w, 2)) == 1 and sum(
            p * x for p, x in distribution(n, w, 2)
        ) == q(n, w)
        c["pairs"] += 1
        c["strict_nonmyopic"] += g == 0 and g2 > 0
        if example is None and g == 0 and g2 > 0:
            example = dict(n=n, w=w, other=[n2, w2], g1=str(g), g2=str(g2))
    # Decision-error bound including STOP as zero marginal utility.
    rng = random.Random(116)
    for _ in range(2000):
        v = [F(0), F(rng.randrange(-100, 101), 100), F(rng.randrange(-100, 101), 100)]
        err = [F(0), F(rng.randrange(-20, 21), 100), F(rng.randrange(-20, 21), 100)]
        pred = [a + b for a, b in zip(v, err)]
        i = max(range(3), key=pred.__getitem__)
        assert max(v) - v[i] <= 2 * max(map(abs, err))
        c["decision_bound"] += 1
    # Alias identity: identical terminal action means no payoff or tail cost difference.
    for k0, k1, y, t in product(range(4), range(4), (-1, 0, 1), range(4)):
        u0 = F(y) - F(k0 + t, 128)
        u1 = F(y) - F(k1 + t, 128)
        assert u1 - u0 == F(k0 - k1, 128)
        c["alias_identity"] += 1
    return dict(
        counts=dict(c),
        witness=example,
        scope="rational beta endpoint surrogate and finite policy error bound; not iid MCTS",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
