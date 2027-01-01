"""Finite exact count-credit and inherited evidence identities."""

from fractions import Fraction as F
from itertools import product
from collections import Counter
import json


def credits(ns, eligible, B, mode):
    N = sum(ns)
    if mode in (0, 1, 2):
        return False, B, 0
    if mode == 3:
        return False, max(0, B - N), 0
    q = sorted(eligible, key=lambda i: (ns[i], i), reverse=True)
    d = 0 if len(q) < 2 else ns[q[0]] - ns[q[1]] + int(q[1] < q[0])
    return d > B, max((B + 1) // 2, max(0, B - N), min(d, B)), d


def check():
    c = Counter()
    for n, m, q, p in product(range(9), range(1, 9), (-1, 0, 1), (-1, 0, 1)):
        old = F(n * q + m * p, n + m)
        assert old - p == F(n, n + m) * (q - p)
        assert abs(old - p) <= F(2 * n, n + m)
        c["pooling"] += 1
    for ns in product(range(7), repeat=4):
        for mask in range(1, 16):
            es = [i for i in range(4) if mask >> i & 1]
            for B in (1, 2, 4, 8):
                reset, f, d = credits(ns, es, B, 4)
                assert 0 <= f <= B and f >= (B + 1) // 2
                q = sorted(es, key=lambda i: (ns[i], i), reverse=True)
                if len(q) > 1:
                    assert all(
                        (ns[q[1]] + k, q[1]) < (ns[q[0]], q[0]) for k in range(d)
                    )
                    assert (ns[q[1]] + d, q[1]) > (ns[q[0]], q[0])
                    if not reset:
                        assert f >= d
                assert reset == (d > B)
                c["credit_checks"] += 1
    # Total variation contraction bound for an arbitrary finite mixture
    # of earlier selected-path returns and new returns. Not iid.
    for n, m in product(range(1, 9), repeat=2):
        for x, y in product(range(n + 1), range(m + 1)):
            old = F(x, n)
            new = F(y, m)
            mix = F(x + y, n + m)
            assert abs(mix - new) == F(n, n + m) * abs(old - new)
            c["empirical_tv"] += 1
    return dict(
        counts=dict(c),
        scope="exact finite count/mean algebra and alternate-overturn budget; no strength or independence guarantee",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
