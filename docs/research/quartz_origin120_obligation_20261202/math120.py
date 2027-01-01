"""Independent finite proof-obligation reference. INF means unavailable in this
bounded representation, NOT a game-theoretic loss or draw."""

import sys, json, random, collections as C
from pathlib import Path
from itertools import product
from fractions import Fraction as F

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "quartz_origin119_frontier_20261202")
)
from math119 import Frontier
from delta112 import dec, terminal, bits, minimax

INF = 1_000_000


class Obligation(Frontier):
    def pair(self, t=None):
        t = self.root if t is None else t
        if t.l == t.u:
            return (0 if t.l == 1 else INF, 0 if t.l == -1 else INF)
        if not t.queried:
            return (1, 1)
        if not t.order:
            return (INF, INF)
        ps = [self.pair(c) for c in t.children] + [(1, 1)] * (
            len(t.order) - len(t.children)
        )
        return (min(p[1] for p in ps), min(INF, sum(p[0] for p in ps)))

    def directed(self, t, g):
        p = self.pair(t)
        if g == 0:
            g = 1 if p[0] <= p[1] else -1
        work = p[0 if g == 1 else 1]
        if work == 0 or work >= INF:
            return False
        if not t.queried:
            self.query(t)
            return True
        options = []
        for j, c in enumerate(t.children):
            w = self.pair(c)[1 if g == 1 else 0]
            if 0 < w < INF:
                options.append((w, j))
        if len(t.children) < len(t.order):
            options.append((1, len(t.children)))
        assert options, (p, g)
        # OR cheapest witness; AND hardest outstanding obligation first.
        _, j = min(options, key=lambda x: (x[0] if g == 1 else -x[0], x[1]))
        if j == len(t.children):
            from math119 import Node

            m = t.order[j]
            c = Node(t.b, t.a | m, t.d - 1)
            t.children.append(c)
            self.query(c)
        else:
            assert self.directed(t.children[j], -g)
        self.refresh(t)
        return True

    def run(self, g, budget):
        q = self.queries
        while self.queries - q < budget:
            if not self.directed(self.root, g):
                break
        assert self.queries - q <= budget
        return self.result()


def recommendation(arms):
    wins = [i for i, x in enumerate(arms) if x["exact"] == 1]
    if wins:
        return wins[0]
    if all(x["exact"] is not None for x in arms):
        return max(range(len(arms)), key=lambda i: (arms[i]["exact"], arms[i]["n"], i))
    return max(
        [i for i, x in enumerate(arms) if x["exact"] != -1] or list(range(len(arms))),
        key=lambda i: (arms[i]["n"], i),
    )


def score(arms, i, g, w):
    # g is child-to-move goal, sign at root is -g.
    if not 0 < w < INF or arms[i]["exact"] is not None:
        return 0.0
    mu = [
        float(x["exact"])
        if x["exact"] is not None
        else max(-1.0, min(1.0, x["w"] / (x["n"] + 2)))
        for x in arms
    ]
    r = recommendation(arms)
    s = -g
    p = (1 + s * mu[i]) / 2
    x = [dict(a) for a in arms]
    x[i]["exact"] = s
    rp = recommendation(x)
    mu[i] = s
    return p * max(0.0, mu[rp] - mu[r]) / w


def check():
    ct = C.Counter()
    stack = [(0, 0)]
    seen = set()
    witness = None
    while stack:
        a, b = stack.pop()
        if (a, b) in seen:
            continue
        seen.add((a, b))
        if terminal(a, b, 3, 3) is not None:
            continue
        v = minimax(a, b, 3, 3)
        ct["states"] += 1
        traces = []
        for g in (-1, 0, 1):
            x = Obligation(a, b, 3, 3)
            y = Obligation(a, b, 3, 3)
            x.run(g, 64)
            y.run(g, 16)
            y.run(g, 48)
            assert (
                x.trace == y.trace and x.result() == y.result() and x.pair() == y.pair()
            )
            l, u = x.result()
            p, m = x.pair()
            assert l <= v <= u and x.queries <= 64
            assert (p == 0) == (l == u == 1) and (m == 0) == (l == u == -1)
            ct["partition_checks"] += 1
            ct["exact"] += l == u
            traces.append(x.trace.copy())
            x.run(-g, 16)
            ll, uu = x.result()
            assert l <= ll <= v <= uu <= u
            ct["switch_checks"] += 1
        if traces[0] != traces[2]:
            ct["different_goal_traces"] += 1
            if witness is None:
                witness = dict(
                    a=a, b=b, minus_queries=len(traces[0]), plus_queries=len(traces[2])
                )
        for m in bits(511 ^ (a | b)):
            stack.append((b, a | m))
    # Exact min/sum recurrence of minimum independent abstract leaf assignments.
    for n in (2, 3, 4):
        for known in product((None, -1, 0, 1), repeat=n):
            idx = [i for i, v in enumerate(known) if v is None]
            plus = min(0 if v == -1 else 1 if v is None else INF for v in known)
            minus = min(
                INF, sum(0 if v == 1 else 1 if v is None else INF for v in known)
            )
            cp = cm = INF
            for vals in product((None, -1, 0, 1), repeat=len(idx)):
                t = list(known)
                for i, v in zip(idx, vals):
                    t[i] = v
                c = sum(v is not None for v in vals)
                if -1 in t:
                    cp = min(cp, c)
                if all(v == 1 for v in t):
                    cm = min(cm, c)
            assert (cp, cm) == (plus, minus)
            ct["abstract_leaf_checks"] += 1
    # Conditional readout improvement for exact hypothetical observations.
    for n0, n1, w0, w1, e0, e1 in product(
        (0, 3), (0, 3), (-1, 0, 1), (-1, 0, 1), (None, -1, 0, 1), (None, -1, 0, 1)
    ):
        a = [dict(n=n0, w=n0 * w0, exact=e0), dict(n=n1, w=n1 * w1, exact=e1)]
        for i, g in product(range(2), (-1, 1)):
            z = score(a, i, g, 1)
            assert 0 <= z <= 2
            ct["score_checks"] += 1
    # Genuine distinct work order on a larger sampled state, even when small
    # E5 leaves are mostly already solved.
    rng = random.Random(12020261202)
    for _ in range(160):
        a = b = 0
        for _ in range(rng.randrange(4, 25)):
            m = rng.choice(list(bits(((1 << 49) - 1) ^ (a | b))))
            if terminal(a | m, b, 7, 4) == 1:
                break
            a, b = b, a | m
        x = Obligation(a, b)
        y = Obligation(a, b)
        z = Obligation(a, b)
        x.run(-1, 64)
        y.run(1, 64)
        z.run(0, 64)
        old = dec(a, b, 7, 4, 49)[0]
        for t in (x, y, z):
            assert t.queries <= 64
            l, u = t.result()
            if old is not None:
                assert l == u == old
        if x.root.l == x.root.u and y.root.l == y.root.u:
            assert x.result() == y.result()
        ct["random7"] += 1
        ct["different7_traces"] += x.trace != y.trace
    return dict(
        counts=dict(ct),
        witness=witness,
        scope="exact small-game minimax and finite abstract leaf completion work; cost counts not calibrated actual future oracle work",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
