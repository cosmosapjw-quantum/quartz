"""Independent bound/reference readout. A proof query is a path-node oracle call."""

from pathlib import Path
import sys, random, json, collections as C
from itertools import product

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "quartz_origin120_obligation_20261202")
)
from math120 import Obligation, INF, recommendation, terminal, bits, minimax

VALUES = (None, -1, 0, 1)


def outcomes(t, rem):
    l, u = t.result()
    if l == u:
        return [-l]
    v = [None]
    p, m = t.pair()
    if p <= rem:
        v.append(-1)
    if m <= rem:
        v.append(1)
    if (
        rem > 0
        and (t.root.a | t.root.b).bit_count() + t.root.d >= t.n * t.n
        and l <= 0 <= u
    ):
        v.append(0)
    return v


def redundant(arms, i, vs, j=None, ws=(None,)):
    # Current branch may terminate entire baseline on a win.
    # Readout only, not internal certificate equality.
    if vs == [None]:
        return 1
    for w in ws:
        h = [dict(x) for x in arms]
        if j is not None:
            h[j]["exact"] = w
        omit = recommendation(h)
        for v in vs:
            h[i]["exact"] = v
            if j is not None:
                h[j]["exact"] = None if v == 1 else w
            if recommendation(h) != omit:
                return 0
    return 2


def scan(arms, cand, states, mode):
    """Same branch schedule T; optional checks only after actual first16."""
    h = [dict(x) for x in arms]
    receipts = []
    cuts = []
    for k, (i, (a, b)) in enumerate(zip(cand, states)):
        if any(x["exact"] == 1 for x in h):
            break
        g = 1 if k == 0 else -1
        t = Obligation(a, b)
        s = []
        for quantum in (16, 48):
            need = t.pair()[int(g == -1)]
            if need == 0 or need >= INF:
                break
            before = t.queries
            wb = t.pair()
            if before and mode >= 1:
                vs = outcomes(t, 64 - before)
                j = cand[k + 1] if k + 1 < len(cand) else None
                ws = (
                    [None, -1, 1] + ([0] if (a | b).bit_count() + 3 >= 49 else [])
                    if j is not None
                    else [None]
                )
                reason = (
                    1
                    if vs == [None]
                    else redundant(h, i, vs, j, ws)
                    if mode >= 2
                    else 0
                )
                if reason:
                    cuts.append(
                        dict(
                            index=i,
                            before=before,
                            work=list(wb),
                            possible=vs,
                            suffix=j,
                            suffix_possible=ws,
                            reason=reason,
                        )
                    )
                    break
            l, u = t.run(g, quantum)
            paid = t.queries - before
            assert paid > 0
            s.append(
                dict(
                    goal=g,
                    budget=quantum,
                    before=before,
                    paid=paid,
                    interval=[-u, -l],
                    work_before120=list(wb),
                    work_after120=list(t.pair()),
                )
            )
            if l == u:
                break
        l, u = t.result()
        v = -l if l == u else None
        if v is not None:
            h[i]["exact"] = v
        receipts.append(
            dict(
                index=i,
                value=v,
                queries=t.queries,
                trace=[list(q[:3]) for q in t.trace],
                slices=s,
            )
        )
    return dict(
        recommended=recommendation(h),
        branches=receipts,
        cuts=cuts,
        queries=sum(p["queries"] for p in receipts),
    )


def check():
    ct = C.Counter()
    # Exhaust all abstract allowed result sets for two candidate slots and
    # all ternary/exact combinations for the other two arms.
    sets = [
        [v for k, v in enumerate(VALUES) if mask >> k & 1] for mask in range(1, 16, 2)
    ]
    for ns in product((0, 1, 3), repeat=4):
        for e in product(VALUES, repeat=2):
            arms = [
                dict(n=n, w=0, exact=None if k < 2 else e[k - 2])
                for k, n in enumerate(ns)
            ]
            for vs, ws in product(sets, repeat=2):
                r = redundant(arms, 0, vs, 1, ws)
                ct["readout_sets"] += 1

                # Independently enumerate executions with early stop at +1.
                def rec(v, w):
                    h = [dict(a) for a in arms]
                    h[0]["exact"] = v
                    if v != 1:
                        h[1]["exact"] = w
                    return recommendation(h)

                truth = all(rec(v, w) == rec(None, w) for v, w in product(vs, ws))
                assert bool(r) == truth
                ct["readout_redundant"] += bool(r)
    # Bound test: exhaustive reachable 3x3, every goal, every prefix 0..16,
    # compare all later exact outcomes within remaining budget, draws included.
    seen = set()
    stack = [(0, 0)]
    while stack:
        a, b = stack.pop()
        if (a, b) in seen:
            continue
        seen.add((a, b))
        if terminal(a, b, 3, 3) is not None:
            continue
        ct["small_states"] += 1
        for g in (-1, 1):
            t = Obligation(a, b, 3, 3, depth=3)
            for cap in (0, 1, 4, 8, 16):
                t.run(g, max(0, cap - t.queries))
                for rem in (0, 1, 4, 8, 16):
                    x = Obligation(a, b, 3, 3, depth=3)
                    x.run(g, t.queries)
                    x.run(g, rem)
                    l, u = x.result()
                    v = -l if l == u else None
                    assert v in outcomes(t, rem), (
                        a,
                        b,
                        g,
                        cap,
                        rem,
                        t.result(),
                        x.result(),
                        t.pair(),
                    )
                    ct["bound_checks"] += 1
            for m in []:
                pass
        for m in bits(511 ^ (a | b)):
            stack.append((b, a | m))
    return dict(
        counts=dict(ct),
        scope="finite abstract readout sets and bounded exact small-game proof continuations; no population claim",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
