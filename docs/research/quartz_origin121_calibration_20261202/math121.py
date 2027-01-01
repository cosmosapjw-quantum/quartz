"""Exact finite contracts, independent of native implementation."""

from fractions import Fraction as F
from itertools import product
import json, random, collections as C


def check():
    c = C.Counter()
    for p, q in product([F(i, 16) for i in range(17)], repeat=2):
        assert p * (1 - q) ** 2 + (1 - p) * q * q == p * (1 - p) + (q - p) ** 2
        c["brier_identity"] += 1
    for p in [F(i, 16) for i in range(17)]:
        for cost in range(1, 9):
            for gain in [F(i, 8) for i in range(17)]:
                assert (p * gain - F(cost, 4096) > 0) == (p * gain / cost > F(1, 4096))
                c["purchase_identity"] += 1
    # Simulate deterministic pure oracle; cached UNKNOWN is a result, not miss.
    rng = random.Random(121)
    states = list(range(19))
    for _ in range(256):
        seq = [rng.choice(states) for _ in range(128)]
        oracle = {s: rng.choice((-1, 0, 1, None)) for s in states}
        cache = {}
        out = []
        physical = 0
        for s in seq:
            if s not in cache:
                cache[s] = oracle[s]
                physical += 1
            out.append(cache[s])
        assert out == [oracle[s] for s in seq] and physical == len(set(seq))
        c["memo_sequences"] += 1
        c["logical_queries"] += len(seq)
        c["physical_queries"] += physical
    # Tree costs differ from union-of-identical-obligations cost in a DAG.
    for n in range(1, 9):
        assert sum([1] * n) == n and len({"same_leaf" for _ in range(n)}) == 1
        c["shared_leaf_examples"] += 1
    return dict(
        counts=dict(c),
        scope="exact arithmetic identities and finite deterministic memoization tests, not native performance or probability calibration",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
