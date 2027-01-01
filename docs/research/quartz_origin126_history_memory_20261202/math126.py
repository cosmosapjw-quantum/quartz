"""Exact finite binary-history and cache-retention contracts."""

import json, random, itertools, collections as C
from fractions import Fraction as F


def encode(h, reset=0, n=49):
    b = sum(1 << m for m in h[::2])
    w = sum(1 << m for m in h[1::2])
    pc = len(h) % 2
    recent = list(reversed(h[max(reset, len(h) - 7) :]))
    out = []
    for t in range(8):
        erase = sum(1 << m for m in recent[:t])
        a = b & ~erase
        c = w & ~erase
        out.extend((a, c) if not pc else (c, a))
    return tuple(out) + (1 - pc,)


def check():
    c = C.Counter()
    rng = random.Random(126)
    # Real encoder recurrence on all distinct permutations of four cells.
    for h in itertools.permutations(range(6), 4):
        a = encode(h)
        b = encode(h, 4)
        assert a[:2] == b[:2] and a[-1] == b[-1] and a != b
        c["reset_examples"] += 1
    # If same descendant extends same actual history, equality always;
    # reset cuts off earlier moves still within 7 recorded plies.
    for _ in range(2048):
        h = rng.sample(range(49), 16)
        for root in range(0, 9, 2):
            for advance in (2, 4):
                for depth in range(0, 8):
                    end = root + advance + depth
                    if end > 16:
                        continue
                    a = encode(h[:end], root)
                    b = encode(h[:end], root + advance)
                    assert (a == b) == (depth >= 7)
                    c["reset_descendant_checks"] += 1
    # Exact LRU pruning deletes unreachable keys: remaining query stream
    # has monotone masks. Use full distinct key identity, not just masks.
    for cap in (1, 2, 4, 8, 16):
        for _ in range(256):
            seq = []
            root = 0
            for t in range(8):
                root |= 1 << t
                req = [(root | rng.randrange(256), rng.randrange(4)) for _ in range(7)]
                seq.append((root, req))
            lru = C.OrderedDict()
            pr = C.OrderedDict()
            for r, req in seq:
                pr = C.OrderedDict((k, v) for k, v in pr.items() if k[0] & r == r)
                for k in req:
                    assert k not in lru or k in pr
                    for m in (lru, pr):
                        m[k] = True
                        m.move_to_end(k)
                        if len(m) > cap:
                            m.popitem(last=False)
                    c["lru_prune_queries"] += 1
    # Cost condition exact rational checks.
    for h, n, hit, miss in itertools.product(
        range(11), range(1, 6), range(5), range(5)
    ):
        if n <= hit:
            continue
        p = F(h, 10)
        assert (p * (n - hit) - (1 - p) * miss > 0) == (p > F(miss, n - hit + miss))
        c["cost_threshold"] += 1
    # Algebraic count contraction: exact integer reward sums; not float state parity.
    for n, k, v in itertools.product(range(17), range(17), (-1, 0, 1)):
        w = F(n, 3)
        assert sum([F(v)] * k, w) == w + k * v
        c["backup_arithmetic"] += 1
    return dict(
        counts=dict(c),
        scope="exact finite encoder/rank-independent LRU/cost identities; not native evaluator correctness or contraction of PUCT path",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
