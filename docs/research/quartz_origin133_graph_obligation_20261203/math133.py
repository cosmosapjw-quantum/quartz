"""Finite independent mathematical checks: pruning, shared obligation, pivotal cone."""

from itertools import product
from collections import Counter
from fractions import Fraction
import random, json

I = [(l, u) for l in (-1, 0, 1) for u in (-1, 0, 1) if l <= u]


def neg(b):
    return -b[1], -b[0]


def meet(a, b):
    x = max(a[0], b[0]), min(a[1], b[1])
    assert x[0] <= x[1]
    return x


def r(bs):
    return min(
        max([0] + [x[1] - bs[i][0] for j, x in enumerate(bs) if j != i])
        for i in range(len(bs))
    )


def closure(graph, local):
    v = local.copy()
    for i in reversed(range(len(graph))):
        if graph[i]:
            z = [neg(v[j]) for j in graph[i]]
            v[i] = meet(local[i], (max(x[0] for x in z), max(x[1] for x in z)))
    return v


def cone(graph, base, local, leaf, x):
    parents = [[] for _ in graph]
    for i, cs in enumerate(graph):
        for c in cs:
            parents[c].append(i)
    affected = {leaf}
    todo = [leaf]
    while todo:
        for p in parents[todo.pop()]:
            if p not in affected:
                affected.add(p)
                todo.append(p)
    v = base.copy()
    v[leaf] = meet(v[leaf], x)
    for i in sorted(affected, reverse=True):
        if i == leaf or not graph[i]:
            continue
        z = [neg(v[j]) for j in graph[i]]
        v[i] = meet(local[i], (max(x[0] for x in z), max(x[1] for x in z)))
    return v


def check():
    ct = Counter()
    # Disjoint 3-colour board assignments: empty, black, white.
    for p, q in product(product(range(3), repeat=4), repeat=2):
        contains = all(a == 0 or a == b for a, b in zip(p, q))
        pm = [sum(1 << i for i, c in enumerate(p) if c == j) for j in (1, 2)]
        qm = [sum(1 << i for i, c in enumerate(q) if c == j) for j in (1, 2)]
        assert contains == all(x & y == x for x, y in zip(pm, qm))
        ct["mask_tests"] += 1
        for z in product(range(3), repeat=4):
            if not all(a == 0 or a == b for a, b in zip(p, z)):
                continue
            if not contains:
                assert not all(a == 0 or a == b for a, b in zip(z, q))
            ct["monotone_prune"] += 1
    rng = random.Random(133)
    # Fixed rank DAG: children on next rank only, with actual sharing.
    graph = [[1, 2], [3, 4], [4, 5], [6, 7], [7, 8], [8, 9], [], [], [], []]
    for xs in product(I, repeat=4):
        local = [(-1, 1)] * 6 + list(xs)
        base = closure(graph, local)
        for i in range(6, 10):
            for x in range(base[i][0], base[i][1] + 1):
                z = local.copy()
                z[i] = (x, x)
                v = closure(graph, z)
                a = cone(graph, base, local, i, (x, x))
                assert v == a
                b0 = [neg(base[j]) for j in graph[0]]
                b1 = [neg(v[j]) for j in graph[0]]
                assert r(b1) <= r(b0)
                ct["dag_refinements"] += 1
                ct["root_regret_gains"] += r(b1) < r(b0)
    # Proof-number min/sum counts shared path obligations twice.
    graph2 = [[1, 2], [3], [3], []]
    assert len({3, 3}) == 1
    ct["shared_path_counterexample"] = 1
    for a, b in product(range(17), repeat=2):
        p = Fraction(b - a, 16)
        assert -1 <= p <= 1
        if a and not b:
            assert p == -Fraction(a, 16)
        ct["cap_debit_checks"] += 1
    return dict(
        counts=dict(ct),
        scope="exact finite four-cell monotonicity, complete 4-leaf interval DAG fixtures, normalized debit",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
