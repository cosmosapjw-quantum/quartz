"""Independent exact goal-directed bounded proof; no Rust implementation reuse."""

import sys, random, json, collections as C
from pathlib import Path
from fractions import Fraction as F
from itertools import product, permutations

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "quartz_origin112_incremental_20261202"),
)
from delta112 import dec, terminal, bits, minimax, windows


def solve_goal(a, b, goal, n=7, k=4, depth=3, cap=64):
    full = (1 << (n * n)) - 1
    W = windows(n, k)
    ct = C.Counter()

    def leaf(a, b):
        if ct["queries"] >= cap:
            return None, False
        ct["queries"] += 1
        v = terminal(a, b, n, k)
        if v is None:
            v = dec(a, b, n, k, 49)[0]
        return v, True

    def expand(a, b, g, d):
        if not d or ct["queries"] >= cap:
            return False
        e = full ^ (a | b)
        opp = 0
        own = 0
        twos = []
        threes = []
        for w in W:
            empt = w & e
            c = empt.bit_count()
            if not w & a and c == 1:
                opp |= empt
            if not w & b:
                if c == 1:
                    own |= empt
                if c == 2:
                    twos.append(empt)
                if c == 3:
                    threes.append(empt)
        assert not own and opp.bit_count() <= 1
        if opp:
            ct["forced_skips"] += e.bit_count() - 1
        moves = sorted(
            bits(opp or e),
            key=lambda m: (
                -sum(bool(w & m) for w in twos),
                -sum(bool(w & m) for w in threes),
                m,
            ),
        )
        unknown = []
        for m in moves:
            v, ok = leaf(b, a | m)
            if not ok:
                return False
            if g == 1 and v == -1:
                return True
            if g == -1 and v is not None and v != 1:
                return False
            if v is None:
                unknown.append(m)
        if not unknown:
            return g == -1
        if d == 1:
            return False
        for m in unknown:
            yes = expand(b, a | m, -g, d - 1)
            if g == 1 and yes:
                return True
            if g == -1 and not yes:
                return False
        return g == -1

    v, ok = leaf(a, b)
    yes = ok and (v == goal if v is not None else expand(a, b, goal, depth))
    return (goal if yes else None), dict(ct)


def check():
    ct = C.Counter()
    seen = set()
    stack = [(0, 0)]
    while stack:
        a, b = stack.pop()
        if (a, b) in seen:
            continue
        seen.add((a, b))
        if terminal(a, b, 3, 3) is not None:
            continue
        v = minimax(a, b, 3, 3)
        ct["states"] += 1
        for g, cap in product((-1, 1), (0, 1, 8, 64)):
            u, c = solve_goal(a, b, g, 3, 3, 3, cap)
            assert c.get("queries", 0) <= cap and (u is None or u == v == g)
            ct["checks"] += 1
            ct["certs"] += u is not None
        for m in bits(511 ^ (a | b)):
            stack.append((b, a | m))
    # Exact expected-work ordering theorem on independent fixed-probability tests.
    for p1, p2, c1, c2 in product(
        (F(1, 4), F(1, 2), F(3, 4)), (F(1, 4), F(1, 2), F(3, 4)), (1, 2, 4), (1, 2, 4)
    ):
        z = c1 + (1 - p1) * c2 - (c2 + (1 - p2) * c1)
        assert z == p2 * c1 - p1 * c2
        assert (z <= 0) == (p1 / c1 >= p2 / c2)
        ct["ordering_checks"] += 1
    rng = random.Random(11820261202)
    for _ in range(150):
        a = b = 0
        for _ in range(rng.randrange(4, 29)):
            m = rng.choice(list(bits(((1 << 49) - 1) ^ (a | b))))
            if terminal(a | m, b, 7, 4) == 1:
                break
            a, b = b, a | m
        old = dec(a, b, 7, 4, 49)[0]
        u, c = solve_goal(a, b, 1)
        v, d = solve_goal(a, b, -1)
        assert not (u is not None and v is not None)
        if old is not None:
            assert u == old if old == 1 else v == old
        ct["random7"] += 1
        ct["plus"] += u is not None
        ct["minus"] += v is not None
    return dict(
        counts=dict(ct),
        scope="exact small-game oracle comparison; sampled 7x7 polarity consistency, no population inference",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
