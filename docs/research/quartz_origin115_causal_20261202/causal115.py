"""Finite algebraic checks of exact loss exclusion and paired tail utility."""

from itertools import product
from fractions import Fraction as F
from collections import Counter
import json, random


def readout(values, visits, on):
    if on:
        wins = [i for i, v in enumerate(values) if v == 1]
        if wins:
            return wins[0]
        if all(v is not None for v in values):
            return max(range(len(values)), key=lambda i: (values[i], visits[i], i))
        keep = [i for i, v in enumerate(values) if v != -1]
        if not keep:
            keep = list(range(len(values)))
    else:
        keep = list(range(len(values)))
    return max(keep, key=lambda i: (visits[i], i))


def admissible(exact):
    keep = [i for i, v in enumerate(exact) if v != -1]
    return keep or list(range(len(exact)))


def check():
    ct = Counter()
    for n in (2, 3, 4):
        for exact in product((None, -1, 0, 1), repeat=n):
            unknown = [i for i, v in enumerate(exact) if v is None]
            keep = admissible(exact)
            for vals in product((-1, 0, 1), repeat=len(unknown)):
                true = list(exact)
                for i, v in zip(unknown, vals):
                    true[i] = v
                assert max(true[i] for i in keep) == max(true)
                ct["minimax_completion_checks"] += 1
                if 1 in exact or not unknown:
                    for ns in product((0, 1, 3), repeat=n):
                        assert true[readout(exact, ns, True)] == max(true)
                        ct["exact_readout_checks"] += 1
            for ns in product((0, 1, 3), repeat=n):
                i = readout(exact, ns, True)
                if 1 not in exact and unknown and any(v != -1 for v in exact):
                    assert exact[i] != -1
                ct["readout_checks"] += 1
    # Exact deterministic common-tail identity and oracle headroom.
    l = F(1, 128)
    for y0, y1, c0, c1, t0, t1, j in product(
        (-1, 0, 1), (-1, 0, 1), range(3), range(3), range(3), range(3), (0, 1)
    ):
        if not j and (y0 != y1 or t0 != t1):
            continue
        d = F(y1 - y0) - l * (c1 + t1 - c0 - t0)
        rhs = -l * (c1 - c0) + j * (F(y1 - y0) - l * (t1 - t0))
        assert d == rhs
        if not j and c1 >= c0:
            assert d <= 0
        ct["paired_cost_identity"] += 1
    rng = random.Random(115)
    for _ in range(1000):
        rows = [[F(rng.randrange(-10, 11), 10) for _ in range(3)] for _ in range(5)]
        o = sum(max(r) for r in rows) / len(rows)
        f = max(sum(r[j] for r in rows) / len(rows) for j in range(3))
        assert o >= f
        d = [r[1] - r[0] for r in rows]
        assert sum(max(F(0), x) for x in d) / len(d) - max(
            F(0), sum(d) / len(d)
        ) == min(sum(max(F(0), x) for x in d), sum(max(F(0), -x) for x in d)) / len(d)
        ct["oracle_checks"] += 1
    return dict(
        counts=dict(ct),
        scope="finite exact ternary minimax completions, visit readout and deterministic common-tail cost algebra; not MCTS strength",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
