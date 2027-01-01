from fractions import Fraction as F
from itertools import product
import json

I = [(l, u) for l in (-1, 0, 1) for u in (-1, 0, 1) if l <= u]


def slow(a):
    return min(
        max([0] + [u - a[i][0] for j, (_, u) in enumerate(a) if j != i])
        for i in range(len(a))
    )


def fast(a):
    us = sorted((u for _, u in a), reverse=True)
    v = us[0]
    w = us[1] if len(us) > 1 else -1
    return min(max(0, (w if u == v else v) - l) for l, u in a)


def meet(x, y):
    return max(x[0], y[0]), min(x[1], y[1])


def reduce(a, i, obs):
    z = meet(a[i], obs[:2])
    assert z[0] <= z[1]
    return a[:i] + (z,) + a[i + 1 :]


# Each row is a coherent vector of outcomes, not separately sampled marginals.
def gain(a, row, i, j=None, price=F(1, 64)):
    x = reduce(a, i, row[i])
    c = row[i][2]
    if j is not None:
        x = reduce(x, j, row[j])
        c += row[j][2]
    return F(slow(a) - slow(x)) - price * c


def values(a, rows):
    n = len(rows)
    first = []
    second = []
    for i in (0, 1):
        g = sum(gain(a, r, i) for r in rows) / n
        groups = {}
        for r in rows:
            groups.setdefault(r[i], []).append(r)
        h = (
            sum(
                max(
                    sum(gain(a, r, i) for r in rs),
                    sum(gain(a, r, i, 1 - i) for r in rs),
                )
                for rs in groups.values()
            )
            / n
        )
        first.append(g)
        second.append(h)
    return max(F(0), *first), max(F(0), *second)


def independent(a, rows):
    best1 = best2 = F(0)
    for i in (0, 1):
        observations = sorted({r[i] for r in rows})
        best1 = max(best1, sum(gain(a, r, i) for r in rows) / len(rows))
        for choices in product((False, True), repeat=len(observations)):
            lookup = dict(zip(observations, choices))
            v = sum(gain(a, r, i, 1 - i if lookup[r[i]] else None) for r in rows) / len(
                rows
            )
            best2 = max(best2, v)
    return best1, best2


ct = 0
for n in range(1, 6):
    for a in product(I, repeat=n):
        assert slow(a) == fast(a)
        ct += 1
# Complementarity: three contenders all [-1,0]; both tested rivals must lose.
a = ((-1, 0),) * 3
opts = [(-1, -1, 1), (-1, 0, 1), (-1, -1, 8), (-1, 0, 8)]
checks = synergy = 0
witness = None
for r1, r2, r3 in product(product(opts, repeat=2), repeat=3):
    rows = (r1, r2, r3)
    v = values(a, rows)
    assert v == independent(a, rows) and v[1] >= v[0]
    checks += 1
    if v[0] == 0 and v[1] > 0:
        synergy += 1
        if witness is None:
            witness = dict(rows=rows, value=[str(x) for x in v])


# D4 mask transforms bijective and preserve all connect-four segments.
def trans(m, g):
    x, y = divmod(m, 7)
    if g >= 4:
        y = 6 - y
    for _ in range(g % 4):
        x, y = y, 6 - x
    return 7 * x + y


windows = set()
for x, y in product(range(7), repeat=2):
    for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        if 0 <= x + 3 * dx < 7 and 0 <= y + 3 * dy < 7:
            windows.add(tuple(sorted(7 * (x + i * dx) + y + i * dy for i in range(4))))
for g in range(8):
    assert len({trans(m, g) for m in range(49)}) == 49
    assert {tuple(sorted(trans(m, g) for m in w)) for w in windows} == windows
print(
    json.dumps(
        dict(
            regret_profiles=ct,
            coherent_policy_checks=checks,
            strict_nonmyopic_cases=synergy,
            witness=witness,
            d4_window_checks=len(windows) * 8,
            scope="exact Fraction finite fixture; not a learned engine effect",
        )
    )
)
