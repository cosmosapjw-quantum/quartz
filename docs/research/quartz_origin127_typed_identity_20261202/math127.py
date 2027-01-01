"""Exact state identity, update congruence, and decision distortion checks."""

import itertools as it, random, collections as C, json, sys
from fractions import Fraction as F


def key(h, cut=0):
    a = sum(1 << i for i in h[::2])
    b = sum(1 << i for i in h[1::2])
    s = (len(h) % 2) << 42
    for j, m in enumerate(reversed(h[max(cut, len(h) - 7) :])):
        s |= (m + 1) << (6 * j)
    return a, b, s


def unpack(k):
    a, b, s = k
    out = []
    for j in range(7):
        m = (s >> (6 * j)) & 63
        if m:
            out.append(m - 1)
    return a, b, s >> 42, tuple(out)


def planes(k):
    a, b, c, r = unpack(k)
    out = []
    for j in range(8):
        rem = sum(1 << i for i in r[:j])
        x = a & ~rem
        y = b & ~rem
        out.extend((x, y) if c == 0 else (y, x))
    return tuple(out) + (1 - c,)


def nextkey(k, m):
    a, b, c, r = unpack(k)
    assert not (a | b) & (1 << m)
    if c == 0:
        a |= 1 << m
    else:
        b |= 1 << m
    return (
        a,
        b,
        ((1 - c) << 42) | sum((i + 1) << (6 * j) for j, i in enumerate((m, *r[:6]))),
    )


def check():
    c = C.Counter()
    k2e = {}
    e2k = {}
    for n in range(7):
        for h in it.permutations(range(6), n):
            for cut in range(n + 1):
                k = key(h, cut)
                e = planes(k)
                assert k2e.setdefault(k, e) == e and e2k.setdefault(e, k) == k
                for m in set(range(6)) - set(h):
                    assert nextkey(k, m) == key((*h, m), cut)
                    c["transition"] += 1
                c["identity"] += 1
    rng = random.Random(127)
    for _ in range(5000):
        h = rng.sample(range(49), rng.randrange(8, 35))
        cut = rng.randrange(len(h) + 1)
        k = key(h, cut)
        e = planes(k)
        for j in range(7):
            p = (e[2 * j] ^ e[2 * j + 2]) | (e[2 * j + 1] ^ e[2 * j + 3])
            v = (k[2] >> (6 * j)) & 63
            assert p == (1 << (v - 1) if v else 0)
        c["suffix_recovery"] += 1
    # Bayes value of information for bounded action utilities.
    for q in it.product((-1, 0, 1), repeat=6):
        u = [q[:2], q[2:4], q[4:]]
        v = F(sum(map(max, u)), 3)
        w = max(F(sum(x[a] for x in u), 3) for a in (0, 1))
        assert v >= w
        c["bayes_gap"] += 1
    # Same game state with two evaluator priors; arbitrary merging can
    # reverse a recommendation at one visit (not a game-theoretic error).
    a = key((0, 1, 2, 3))
    b = key((2, 1, 0, 3))
    assert a[:2] == b[:2] and a != b and planes(a) != planes(b)
    return dict(
        counts=dict(c),
        distinct_keys=len(k2e),
        witness=[a, b],
        scope="exact finite key/plane congruence and decision value; no MCTS optimality guarantee",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
