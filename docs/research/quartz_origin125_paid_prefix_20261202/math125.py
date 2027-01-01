"""Exact integer visit-order certificates and deterministic prefix replay."""

from itertools import product
from collections import Counter
import json


def rank(a):
    return sorted(
        (i for i, x in enumerate(a) if x["exact"] is None),
        key=lambda i: (a[i]["n"], i),
        reverse=True,
    )[:2]


def stable(a, r):
    allu = sorted(
        (i for i, x in enumerate(a) if x["exact"] is None),
        key=lambda i: (a[i]["n"], i),
        reverse=True,
    )
    k = 0
    for j, i in enumerate(allu[:2]):
        if not all((a[i]["n"], i) > (a[v]["n"] + r, v) for v in allu[j + 1 :]):
            break
        k += 1
    return allu[:2], k


def eligible(a):
    if any(x["exact"] == 1 for x in a):
        return [next(i for i, x in enumerate(a) if x["exact"] == 1)]
    if all(x["exact"] is not None for x in a):
        v = max(x["exact"] for x in a)
        return [i for i, x in enumerate(a) if x["exact"] == v]
    return [i for i, x in enumerate(a) if x["exact"] != -1]


def rec(a):
    es = eligible(a)
    return max(es, key=lambda i: (a[i]["n"], i))


def invariant(a, r):
    es = eligible(a)
    i = rec(a)
    return all((a[i]["n"], i) > (a[j]["n"] + r, j) for j in es if i != j)


def comp(r, n):
    if n == 1:
        yield (r,)
        return
    for j in range(r + 1):
        for x in comp(r - j, n - 1):
            yield (j,) + x


def check():
    c = Counter()
    for ns in product(range(3), repeat=4):
        for ex in product((None, -1, 0, 1), repeat=4):
            a = [dict(n=n, exact=e) for n, e in zip(ns, ex)]
            for r in range(4):
                u, k = stable(a, r)
                inv = invariant(a, r)
                if not any(e == 1 for e in ex):
                    c["prefix_cases"] += 1
                for x in comp(r, 4):
                    b = [dict(n=v["n"] + z, exact=v["exact"]) for v, z in zip(a, x)]
                    assert rank(b)[:k] == u[:k]
                    if inv:
                        assert rec(b) == rec(a)
                    c["allocation_checks"] += 1
                c["readout_cases"] += 1
                c["invariant_cases"] += inv
    return dict(
        counts=dict(c),
        scope="exhaustive four-arm visit vectors0..2, immutable exact status and all <=3 remaining visit allocations; no statistical best-arm guarantee",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
