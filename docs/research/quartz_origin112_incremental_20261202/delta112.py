"""Exact reduced threat-graph continuation, independent from native Rust."""

import sys, random, itertools, collections as C, json
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "quartz_origin111_proof_20261202")
)
from proof_math111 import windows, profile, shallow, bits, solve, terminal, minimax


def delta(p, m, r):
    e, w, g, tr = p
    remain = e & ~(m | r)
    pressure = g[1].get(r, 0) & ~m
    if pressure.bit_count() >= 2:
        return False, 1, 0
    allowed = pressure or remain
    for x in bits(allowed):
        if (g[0].get(x, 0) & remain).bit_count() >= 2:
            return True, 0, 0
    added = {}
    work = 0
    for t in tr:
        work += 1
        if t & m and not t & r:
            x, y = bits(t & ~m)
            for i, j in ((x, y), (y, x)):
                if i & allowed:
                    added[i] = added.get(i, 0) | j
                    if ((g[0].get(i, 0) & remain) | added[i]).bit_count() >= 2:
                        return True, 0, work
    return False, 0, work


def dec(a, b, n=7, k=4, cap=4):
    p = profile(a, b, n, k)
    e, w, g, tr = p
    v = shallow(p)
    s = C.Counter(profiles=1)
    if v is not None:
        return v, s
    if w[1]:
        s["profiles"] += 1
        if shallow(profile(b, a | w[1], n, k)) == 1:
            return -1, s
    cand = [
        (m, g[0].get(m, 0)) for m in bits(w[1] or e) if g[0].get(m, 0).bit_count() == 1
    ]
    s["candidates"] = len(cand)
    for m, r in cand[:cap]:
        yes, pr, c = delta(p, m, r)
        s.update(delta=1, pressure=pr, triple_checks=c)
        if yes:
            return 1, s
    return None, s


def validate_board(a, b, n, k, ct):
    p = profile(a, b, n, k)
    e, w, g, tr = p
    if shallow(p) is None:
        for m in bits(w[1] or e):
            r = g[0].get(m, 0)
            if r.bit_count() != 1:
                continue
            yes, pr, _ = delta(p, m, r)
            assert yes == (shallow(profile(a | m, b | r, n, k)) == 1), (a, b, m, r)
            ct["delta_cases"] += 1
            ct["delta_positive"] += yes
            ct["pressure_excluded"] += pr
    for cap in (0, 1, 4, 49):
        val, st = dec(a, b, n, k, cap)
        ref, _ = solve(a, b, n, k, "F5", cap)
        assert val == ref, (a, b, n, k, cap, val, ref)
        ct["cap_cases"] += 1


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
        validate_board(a, b, 3, 3, ct)
        v, _ = dec(a, b, 3, 3, 49)
        if v is not None:
            assert v == minimax(a, b, 3, 3)
        ct["small_nonterminal"] += 1
        for m in bits(511 ^ (a | b)):
            stack.append((b, a | m))
    rng = random.Random(11220261202)
    agg = C.Counter()
    extra = []
    for i in range(1600):
        a = b = 0
        for _ in range(rng.randrange(2, 31)):
            m = rng.choice(list(bits(((1 << 49) - 1) ^ (a | b))))
            if terminal(a | m, b, 7, 4) == 1:
                break
            a, b = b, a | m
        validate_board(a, b, 7, 4, ct)
        ct["random7"] += 1
        for mode, cap in (("D5", 4), ("E5", 49)):
            v, s = dec(a, b, 7, 4, cap)
            agg[mode + "_cert"] += v is not None
            for x, y in s.items():
                agg[mode + "_" + x] += y
        if dec(a, b, 7, 4, 4)[0] is None and dec(a, b, 7, 4, 49)[0] is not None:
            extra.append([a, b])
    return dict(
        checks=dict(ct), work=dict(agg), cap_headroom=len(extra), examples=extra[:6]
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
