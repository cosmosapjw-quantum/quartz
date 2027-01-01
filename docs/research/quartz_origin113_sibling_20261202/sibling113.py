"""Exact shared window classification and sparse graph reference."""

import sys, random, collections as C, json
from pathlib import Path
from functools import lru_cache

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "quartz_origin111_proof_20261202")
)
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "quartz_origin112_incremental_20261202"),
)
from proof_math111 import windows, profile, shallow, bits, terminal, minimax
from delta112 import dec, delta


@lru_cache(None)
def inc(n, k):
    return tuple(
        sum(1 << i for i, w in enumerate(windows(n, k)) if w & (1 << m))
        for m in range(n * n)
    )


def cls(a, b, n, k):
    e = ((1 << (n * n)) - 1) ^ (a | b)
    c = [[0] * (k + 1) for _ in (0, 1)]
    for i, w in enumerate(windows(n, k)):
        j = (w & e).bit_count()
        if not w & b:
            c[0][j] |= 1 << i
        if not w & a:
            c[1][j] |= 1 << i
    return c


def after(c, m, n, k):
    I = inc(n, k)[m]
    return [
        [v & ~I for v in c[1]],
        [(c[0][j] & ~I) | ((c[0][j + 1] & I) if j < k else 0) for j in range(k + 1)],
    ]


def materialize(c, a, b, n, k):
    e = ((1 << (n * n)) - 1) ^ (a | b)
    w = [0, 0]
    g = [{}, {}]
    tr = []
    cost = 0
    W = windows(n, k)
    for i in (0, 1):
        for z in bits(c[i][1]):
            w[i] |= W[z.bit_length() - 1] & e
            cost += 1
        for z in bits(c[i][2]):
            x, y = bits(W[z.bit_length() - 1] & e)
            g[i][x] = g[i].get(x, 0) | y
            g[i][y] = g[i].get(y, 0) | x
            cost += 1
    for z in bits(c[0][3]):
        tr.append(W[z.bit_length() - 1] & e)
        cost += 1
    return (e, w, g, tr), cost


def sparse(p, m, r):
    e, w, g, tr = p
    remain = e & ~(m | r)
    pressure = g[1].get(r, 0) & ~m
    if pressure.bit_count() >= 2:
        return False, 0, 0
    allowed = pressure or remain
    fs = [x for x, v in g[0].items() if v.bit_count() >= 2 and x & allowed]
    for x in fs:
        if (g[0][x] & remain).bit_count() >= 2:
            return True, 0, 1
    added = {}
    work = 0
    for t in tr:
        if not t & m:
            continue
        work += 1
        if t & r:
            continue
        x, y = bits(t & ~m)
        for i, j in [(x, y), (y, x)]:
            if i & allowed:
                added[i] = added.get(i, 0) | j
                if ((g[0].get(i, 0) & remain) | added[i]).bit_count() >= 2:
                    return True, work, 0
    return False, work, 0


def verify_parent(a, b, n, k, cnt):
    c = cls(a, b, n, k)
    e = ((1 << (n * n)) - 1) ^ (a | b)
    m_count = 0
    cost = len(windows(n, k))
    for m in bits(e):
        aa, bb = b, a | m
        cp = after(c, m.bit_length() - 1, n, k)
        assert cp == cls(aa, bb, n, k)
        cnt["classification"] += 1
        if terminal(aa, bb, n, k) is not None:
            continue
        p, work = materialize(cp, aa, bb, n, k)
        ref = profile(aa, bb, n, k)
        assert p == ref, (aa, bb, p, ref)
        m_count += 1
        cost += work
        if shallow(p) is None:
            E, W, G, T = p
            for x in bits(W[1] or E):
                r = G[0].get(x, 0)
                if r.bit_count() != 1:
                    continue
                val, sp, _ = sparse(p, x, r)
                v, _, full = delta(p, x, r)
                assert val == v == (shallow(profile(aa | x, bb | r, n, k)) == 1)
                cnt.update(
                    sparse_checks=1,
                    positive=int(val),
                    sparse_triples=sp,
                    full_triples=full,
                )
    cnt.update(
        parents=1,
        children=m_count,
        full_window_visits=m_count * len(windows(n, k)),
        shared_window_visits=cost,
    )


def check():
    small = C.Counter()
    seen = set()
    stack = [(0, 0)]
    while stack:
        a, b = stack.pop()
        if (a, b) in seen:
            continue
        seen.add((a, b))
        if terminal(a, b, 3, 3) is not None:
            continue
        verify_parent(a, b, 3, 3, small)
        for m in bits(511 ^ (a | b)):
            stack.append((b, a | m))
    big = C.Counter()
    rng = random.Random(11320261202)
    for _ in range(700):
        a = b = 0
        for _ in range(rng.randrange(2, 32)):
            m = rng.choice(list(bits(((1 << 49) - 1) ^ (a | b))))
            if terminal(a | m, b, 7, 4) == 1:
                break
            a, b = b, a | m
        verify_parent(a, b, 7, 4, big)
    return dict(
        small=dict(small),
        random7=dict(big),
        incidence=dict(
            min=min(x.bit_count() for x in inc(7, 4)),
            max=max(x.bit_count() for x in inc(7, 4)),
            sum=sum(x.bit_count() for x in inc(7, 4)),
        ),
        scope="exact shared classification and materialized profile equality for all legal children; sparse predicates against old delta and full profile; finite domains",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
