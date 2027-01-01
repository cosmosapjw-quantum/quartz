"""Independent reference for a retained, bounded exact interval tree."""

import sys, random, json, collections as C
from pathlib import Path
from itertools import product

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "quartz_origin112_incremental_20261202"),
)
from delta112 import dec, terminal, bits, minimax, windows


class Node:
    def __init__(self, a, b, d):
        self.a = a
        self.b = b
        self.d = d
        self.l = -1
        self.u = 1
        self.queried = False
        self.order = []
        self.children = []


class Frontier:
    def __init__(self, a, b, n=7, k=4, depth=3):
        self.n = n
        self.k = k
        self.W = windows(n, k)
        self.full = (1 << (n * n)) - 1
        self.root = Node(a, b, depth)
        self.queries = 0
        self.skips = 0
        self.trace = []

    def query(self, t):
        assert not t.queried
        t.queried = True
        self.queries += 1
        v = terminal(t.a, t.b, self.n, self.k)
        if v is None:
            v = dec(t.a, t.b, self.n, self.k, 49)[0]
        self.trace.append((t.a, t.b, t.d, v))
        if v is not None:
            t.l = t.u = v
            return
        if not t.d:
            return
        e = self.full ^ (t.a | t.b)
        opp = 0
        twos = []
        threes = []
        for w in self.W:
            z = w & e
            c = z.bit_count()
            if not w & t.a and c == 1:
                opp |= z
            if not w & t.b:
                assert c != 1
                if c == 2:
                    twos.append(z)
                if c == 3:
                    threes.append(z)
        assert opp.bit_count() <= 1
        if opp:
            self.skips += e.bit_count() - 1
        t.order = sorted(
            bits(opp or e),
            key=lambda m: (
                -sum(bool(w & m) for w in twos),
                -sum(bool(w & m) for w in threes),
                m,
            ),
        )

    def refresh(self, t):
        if not t.order:
            return
        old = t.l, t.u
        t.l = max(
            [-c.u for c in t.children]
            + ([-1] if len(t.children) < len(t.order) else [])
        )
        t.u = max(
            [-c.l for c in t.children] + ([1] if len(t.children) < len(t.order) else [])
        )
        assert old[0] <= t.l <= t.u <= old[1]

    def step(self, t, g):
        if t.l == t.u or (g and not t.l <= g <= t.u):
            return False
        if not t.queried:
            self.query(t)
            return True
        if len(t.children) < len(t.order):
            m = t.order[len(t.children)]
            c = Node(t.b, t.a | m, t.d - 1)
            t.children.append(c)
            self.query(c)
            self.refresh(t)
            return True
        for c in t.children:
            if self.step(c, -g):
                self.refresh(t)
                return True
        return False

    def run(self, g, budget):
        q = self.queries
        while self.queries - q < budget:
            if not self.step(self.root, g):
                break
        assert self.queries - q <= budget
        return self.root.l, self.root.u

    def result(self):
        return self.root.l, self.root.u


def check():
    ct = C.Counter()
    stack = [(0, 0)]
    seen = set()
    while stack:
        a, b = stack.pop()
        if (a, b) in seen:
            continue
        seen.add((a, b))
        if terminal(a, b, 3, 3) is not None:
            continue
        true = minimax(a, b, 3, 3)
        ct["states"] += 1
        for g in (-1, 0, 1):
            x = Frontier(a, b, 3, 3)
            y = Frontier(a, b, 3, 3)
            for cap in (1, 8, 16, 64):
                before = y.queries
                z = y.run(g, cap - before)
                fresh = Frontier(a, b, 3, 3)
                v = fresh.run(g, cap)
                assert v == z and fresh.trace == y.trace and fresh.queries == y.queries
                assert z[0] <= true <= z[1] and y.queries <= cap
                ct["partition_checks"] += 1
                ct["exact"] += z[0] == z[1]
            # Goal changes must preserve all previous intervals and actual game value.
            x.run(g, 8)
            lo, hi = x.result()
            x.run(-g, 8)
            l, u = x.result()
            assert lo <= l <= true <= u <= hi
            ct["switch_checks"] += 1
        for m in bits(511 ^ (a | b)):
            stack.append((b, a | m))
    return dict(
        counts=dict(ct),
        scope="exhaustive reachable 3x3 intervals, identical segmented query trace vs fresh fixed goal/cap, cross-goal monotone bounds; no population performance",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
