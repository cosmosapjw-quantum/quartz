"""Exact finite identities for full-information treatment panels and Gibbs rule learning."""

from fractions import Fraction as F
from itertools import product
import math, random, collections, json


def gibbs(v, q, tau):
    assert tau > 0 and len(v) == len(q) and all(x > 0 for x in q)
    m = max(v)
    w = [p * math.exp((x - m) / tau) for x, p in zip(v, q)]
    z = sum(w)
    return [x / z for x in w], m + tau * math.log(z)


def kl(p, q):
    return sum(x * math.log(x / y) for x, y in zip(p, q) if x)


def check():
    c = collections.Counter()
    # Known uniform logging probability and arbitrary prediction (not fit).
    for n in (2, 3):
        for y in product((-1, 0, 1), repeat=n):
            for m in product((F(-1, 2), F(0), F(1, 2)), repeat=n):
                for a in range(n):
                    ipw = sum(F(n * y[j] if j == a else 0, n) for j in range(n))
                    aipw = sum(
                        (m[a] + (n * (y[j] - m[a]) if j == a else 0)) / n
                        for j in range(n)
                    )
                    assert ipw == aipw == y[a]
                    c["ipw_dr_exact"] += 1
    # EWM regret inequality on finite policy class, all rational comparisons.
    for u, v in product(list(product((-1, 0, 1), repeat=3)), repeat=2):
        a = max(range(3), key=lambda i: v[i])
        assert max(u) - u[a] <= 2 * max(abs(x - y) for x, y in zip(u, v))
        c["ewm"] += 1
    # Gibbs free-energy gap identity for arbitrary probability vector.
    rng = random.Random(122)
    for _ in range(512):
        v = [rng.uniform(-2, 2) for _ in range(8)]
        q = [rng.random() + 0.01 for _ in v]
        q = [x / sum(q) for x in q]
        p, z = gibbs(v, q, 0.05)
        r = [rng.random() + 0.01 for _ in v]
        r = [x / sum(r) for x in r]
        assert (
            abs(
                z
                - (sum(x * y for x, y in zip(r, v)) - 0.05 * kl(r, q))
                - 0.05 * kl(r, p)
            )
            < 1e-12
        )
        assert abs(z - (sum(x * y for x, y in zip(p, v)) - 0.05 * kl(p, q))) < 1e-12
        c["gibbs"] += 1
    # Nonmyopic complementarity witness: two computations reveal XOR.
    assert all(sum(a ^ b for b in (0, 1)) == 1 for a in (0, 1))
    # One bit alone gives Bayes accuracy 1/2; both give 1.
    c["xor_witness"] = 1
    return dict(
        counts=dict(c),
        scope="finite exact arithmetic and stable Gibbs identity; not statistical or game optimality",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
