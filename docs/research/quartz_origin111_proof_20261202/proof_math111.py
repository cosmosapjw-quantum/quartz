"""Independent bitset and explicit small-board negamax checks, finite forcing proof."""

from functools import lru_cache
import random, itertools, collections as C, json


def bits(x):
    while x:
        b = x & -x
        yield b
        x -= b


@lru_cache(None)
def windows(n, k):
    return tuple(
        sum(1 << ((r + i * dr) * n + c + i * dc) for i in range(k))
        for r in range(n)
        for c in range(n)
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]
        if 0 <= r + (k - 1) * dr < n and 0 <= c + (k - 1) * dc < n
    )


def profile(a, b, n=7, k=4):
    full = (1 << (n * n)) - 1
    empty = full ^ (a | b)
    w = [0, 0]
    g = [dict(), dict()]
    tr = []
    for s in windows(n, k):
        e = s & empty
        for i, (x, y) in enumerate(((a, b), (b, a))):
            if s & y:
                continue
            cnt = e.bit_count()
            if cnt == 1:
                w[i] |= e
            elif cnt == 2:
                m, r = bits(e)
                g[i][m] = g[i].get(m, 0) | r
                g[i][r] = g[i].get(r, 0) | m
            elif cnt == 3 and i == 0:
                tr.append(e)
    return empty, w, g, tr


def shallow(p, depth=3):
    e, w, g, _ = p
    if w[0]:
        return 1
    if w[1].bit_count() >= 2:
        return -1
    if depth >= 3 and any(g[0].get(m, 0).bit_count() >= 2 for m in bits(w[1] or e)):
        return 1
    return None


def solve(a, b, n=7, k=4, mode="M5", cap=4):
    p = profile(a, b, n, k)
    e, w, g, tr = p
    v = shallow(p, 2 if mode == "F2" else 3)
    stats = C.Counter(profiles=1)
    if v is not None or mode in ("F2", "F3"):
        return v, stats
    if w[1]:
        stats["profiles"] += 1
        if shallow(profile(b, a | w[1], n, k)) == 1:
            return -1, stats
    # Only candidate moves that force exactly one reply; other wins not certified.
    cs = []
    for m in bits(w[1] or e):
        r = g[0].get(m, 0)
        if r.bit_count() != 1:
            continue
        score = sum(
            (v & ~(m | r)).bit_count() >= 2 for x, v in g[0].items() if not x & (m | r)
        ) + 2 * sum(bool(t & m) and not t & r for t in tr)
        stats["candidates"] += 1
        if mode == "M5" and not score:
            stats["screened"] += 1
            continue
        cs.append((m, r, score))
    if mode == "M5":
        cs.sort(key=lambda z: (-z[2], z[0]))
    for m, r, s in cs[:cap]:
        stats["profiles"] += 1
        stats["probes"] += 1
        if shallow(profile(a | m, b | r, n, k)) == 1:
            return 1, stats
    return None, stats


def terminal(a, b, n, k):
    for x in windows(n, k):
        if a & x == x:
            return 1
        if b & x == x:
            return -1
    return 0 if (a | b).bit_count() == n * n else None


@lru_cache(None)
def minimax(a, b, n, k):
    v = terminal(a, b, n, k)
    if v is not None:
        return v
    return max(-minimax(b, a | m, n, k) for m in bits(((1 << (n * n)) - 1) ^ (a | b)))


def check():
    checked = C.Counter()
    small = C.Counter()
    stack = [(0, 0)]
    seen = set()
    while stack:
        a, b = stack.pop()
        if (a, b) in seen:
            continue
        seen.add((a, b))
        if terminal(a, b, 3, 3) is not None:
            continue
        f = minimax(a, b, 3, 3)
        for mode in ("F2", "F3", "F5", "M5"):
            v, s = solve(a, b, 3, 3, mode)
            if v is not None:
                assert v == f, (a, b, mode, v, f)
                small[mode] += 1
            checked["small_claims"] += 1
        assert solve(a, b, 3, 3, "F5", 64)[0] == solve(a, b, 3, 3, "M5", 64)[0]
        for m in bits(511 ^ (a | b)):
            stack.append((b, a | m))
    rng = random.Random(11120261202)
    big = C.Counter()
    witness = None
    for i in range(1100):
        a = b = 0
        for _ in range(rng.randrange(2, 30)):
            m = rng.choice(list(bits(((1 << 49) - 1) ^ (a | b))))
            if terminal(a | m, b, 7, 4) == 1:
                break
            a, b = b, a | m
        p = profile(a, b)
        e, w, g, tr = p
        for m in bits(w[1] or e):
            if w[0] or w[1].bit_count() >= 2:
                break
            r = g[0].get(m, 0)
            if r.bit_count() != 1:
                continue
            after = profile(a | m, b | r)
            expected = {}
            for x in bits(e & ~(m | r)):
                z = g[0].get(x, 0) & ~(m | r)
                for t in tr:
                    if t & m and not t & r and t & x:
                        z |= t & ~(m | x)
                if z:
                    expected[x] = z
            assert expected == after[2][0] and after[1][0] == 0
            assert after[1][1] == g[1].get(r, 0) & ~m
            checked["graph_transitions"] += 1
        v1, s1 = solve(a, b, mode="F5", cap=64)
        v2, s2 = solve(a, b, mode="M5", cap=64)
        assert v1 == v2
        for mode in ("F2", "F3", "F5", "M5"):
            v, s = solve(a, b, mode=mode)
            big[mode] += v is not None
            for key, num in s.items():
                big[mode + "_" + key] += num
            if (
                mode == "M5"
                and v is not None
                and shallow(p) is None
                and witness is None
            ):
                witness = dict(a=a, b=b, v=v)
        checked["random_states"] += 1
    return dict(
        checked=dict(checked),
        small_nonterminal=len(seen)
        - sum(terminal(a, b, 3, 3) is not None for a, b in seen),
        small_certificates=dict(small),
        big=dict(big),
        witness=witness,
        scope="exhaustive reachable 3x3 k3 minimax for soundness; 1100 reachable 7x7 k4 random states and graph transitions, full forcing-family parity",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
