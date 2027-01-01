"""Independent bounded exact proof reference and masked acquisition checks."""

import sys, random, json, collections as C
from itertools import product
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "quartz_origin112_incremental_20261202"),
)
from delta112 import dec, terminal, bits, minimax


def probe(a, b, n=7, k=4, depth=2, cap=64):
    full = (1 << (n * n)) - 1
    ct = C.Counter()

    def leaf(a, b):
        if ct["queries"] >= cap:
            return None, False
        ct["queries"] += 1
        v = terminal(a, b, n, k)
        if v is None:
            v = dec(a, b, n, k, 49)[0]
        return v, True

    def node(a, b, d):
        v, ok = leaf(a, b)
        if not ok or v is not None or not d:
            return v
        unknown = []
        best = -1
        for m in bits(full ^ (a | b)):
            u, ok = leaf(b, a | m)
            if not ok:
                return None
            if u == -1:
                return 1
            if u is None:
                unknown.append(m)
            else:
                best = max(best, -u)
        if not unknown:
            return best
        if d > 1:
            for m in unknown:
                u = node(b, a | m, d - 1)
                if u == -1:
                    return 1
                if u is None:
                    return (
                        None
                        if ct["queries"] >= cap
                        else finish(a, b, d, unknown, m, best)
                    )
                best = max(best, -u)
            return best
        return None

    # If an unresolved child remains, later siblings can still prove a win;
    # they cannot establish a loss/draw without resolving that child.
    def finish(a, b, d, unknown, m, best):
        for x in unknown[unknown.index(m) + 1 :]:
            if ct["queries"] >= cap:
                break
            if node(b, a | x, d - 1) == -1:
                return 1
        return None

    return node(a, b, depth), ct["queries"]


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
        true = minimax(a, b, 3, 3)
        ct["small_states"] += 1
        for cap in (0, 1, 8, 64):
            v, c = probe(a, b, 3, 3, 2, cap)
            assert c <= cap and (v is None or v == true)
            ct["small_checks"] += 1
            ct["small_exact"] += v is not None
        for m in bits(511 ^ (a | b)):
            stack.append((b, a | m))
    rng = random.Random(11720261202)
    for _ in range(100):
        a = b = 0
        for _ in range(rng.randrange(4, 25)):
            m = rng.choice(list(bits(((1 << 49) - 1) ^ (a | b))))
            if terminal(a | m, b, 7, 4) == 1:
                break
            a, b = b, a | m
        old = dec(a, b, 7, 4, 49)[0]
        v, c = probe(a, b)
        assert c <= 64 and (old is None or v == old)
        ct["random_states"] += 1
        ct["new_exact"] += old is None and v is not None
    # Interval max/negation soundness over incomplete children.
    for n in (2, 3, 4):
        for a in product((None, -1, 0, 1), repeat=n):
            u = [i for i, v in enumerate(a) if v is None]
            lo = max(-1 if v is None else -v for v in a)
            hi = max(1 if v is None else -v for v in a)
            for v in product((-1, 0, 1), repeat=len(u)):
                x = list(a)
                for i, w in zip(u, v):
                    x[i] = w
                assert lo <= max(-w for w in x) <= hi
                ct["interval_completions"] += 1
    for mask in product((False, True), repeat=3):
        avail = [0] + [i + 1 for i, m in enumerate(mask) if m]
        for y in product((-1, 0, 1), repeat=3):
            v = (0,) + y
            i = max(avail, key=lambda j: (v[j], -j))
            assert i in avail and v[i] >= 0 and all(v[i] >= v[j] for j in avail)
            ct["mask_checks"] += 1
    return dict(
        counts=dict(ct),
        scope="complete reachable 3x3 and sampled 7x7; bound soundness and feasible argmax, not population performance",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
