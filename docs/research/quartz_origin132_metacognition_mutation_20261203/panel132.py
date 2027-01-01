"""Coherent empirical panel; one row retains all outcomes at the same native prefix."""

from collections import Counter, defaultdict
import math, json

PRICE = 1 / 64


def regret(bs):
    return min(
        max([0] + [b[1] - a[0] for j, b in enumerate(bs) if j != i])
        for i, a in enumerate(bs)
    )


def feature(bs, pool, ply, viable):
    return [(bs[i][0] + 1) * 3 + bs[i][1] + 1 for i in pool] + [
        int(ply >= 12),
        int(viable <= 3),
    ]


def eligible(bs, i):
    return bs[i][0] != bs[i][1] and bs[i][1] >= max(b[0] for b in bs) and regret(bs) > 0


def refine(bs, i, o):
    a = [tuple(b) for b in bs]
    l, u = a[i]
    a[i] = (max(l, -o[1]), min(u, -o[0]))
    assert a[i][0] <= a[i][1]
    return a


def support(rs):
    return len({r["family"] for r in rs})


def mass(rs):
    return sum(r["weight"] for r in rs)


def second_gain(rs, bs, pool, i):
    rank = 1 - i // 2
    if support(rs) < 2 or not eligible(bs, pool[rank]):
        return None, 0.0
    best, v = None, 0.0
    for j in (rank * 2, rank * 2 + 1):
        gain = sum(
            r["weight"]
            * (
                regret(bs)
                - regret(refine(bs, pool[rank], r["obs"][j]))
                - PRICE * r["obs"][j][2]
            )
            for r in rs
        )
        if gain > v + 1e-12:
            best, v = j, gain
    return best, v


def first(rows, f, bs, pool, two):
    rs = [r for r in rows if r["feature"] == f]
    n = support(rs)
    scores = [0.0] * 4
    if n < 4:
        return None, scores, n
    best, v = None, 0.0
    for i in range(4):
        groups = defaultdict(list)
        for r in rs:
            groups[tuple(r["obs"][i])].append(r)
        z = 0.0
        for o, group in sorted(groups.items()):
            after = refine(bs, pool[i // 2], o)
            z += mass(group) * (regret(bs) - regret(after) - PRICE * o[2])
            if two:
                z += second_gain(group, after, pool, i)[1]
        scores[i] = z / mass(rs)
        if scores[i] > v + 1e-12:
            best, v = i, scores[i]
    return best, scores, n


def second(rows, f, bs, pool, i, o):
    rs = [r for r in rows if r["feature"] == f and r["obs"][i] == list(o)]
    return second_gain(rs, bs, pool, i)[0], support(rs)
