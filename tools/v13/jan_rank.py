"""Relative-rank actions with a finite quota and causal CLIPR credibility updates."""

from bisect import insort, bisect_left
from collections import deque
from functools import lru_cache
import numpy as np
from scipy.special import bdtr
from . import fusion_value as v
from .deep_tree_online import opportunity, buy
from .dev_replay import require

MODES = ("alternate", "gap", "static", "reopen", "rank")


def ordered(samples, t):
    x = np.sort(np.asarray(samples, dtype=float))
    require(
        x.ndim == 1 and len(x) > 0 and np.isfinite(x).all() and t >= 1,
        "invalid empirical law",
    )
    x, n = np.unique(x, return_counts=True)
    p = np.cumsum(n)[:-1] / n.sum()
    # P(U_(r) > p) = P(Bin(t,p) < r). Repeated atoms use their full mass.
    return x[0] + bdtr(np.arange(t)[:, None], t, p[None, :]) @ np.diff(x)


def boundaries(samples, horizon):
    require(horizon > 0 and horizon % 2 == 0, "quota")
    x = np.asarray(samples, dtype=float)
    values = np.zeros(1)
    cut = np.zeros((horizon + 1, horizon + 1))
    q = {}
    for n in range(1, horizon + 1):
        t = horizon - n + 1
        q[t] = ordered(x, t)
        cut[n, 1:n] = np.diff(values)
        new = np.zeros(n + 1)
        new[n] = values[-1] + x.mean()
        new[1:n] = np.maximum(values[1:, None], values[:-1, None] + q[t]).mean(1)
        values = new
    return cut, q, float(values[horizon // 2])


def insert(seq, score, tie):
    require(np.isfinite(score), "invalid score")
    key = (score, tie)
    pos = bisect_left(seq, key)
    insort(seq, key)
    return pos + 1


def ranks(scores):
    seq = []
    return [insert(seq, s, k) for k, s in enumerate(scores)]


def training():
    x = v.streams(v.INPUT)["tictactoe"]
    require(
        len(x) == 168 and len({v.canonical(r["moves"]) for r in x}) == 168,
        "calibration",
    )
    return x[::2]


def raw(r, bank, mode):
    features = v.features(r)
    p = bank.forecast(features)
    if mode == "alternate":
        return 0.0, p
    if mode == "gap":
        a, b = sorted([x for _, x in r["short"]["visit_probs"]] + [0.0], reverse=True)[
            :2
        ]
        return b - a, p
    return bank.quote(features, p)["pair_value"], p


@lru_cache(maxsize=64)
def table(scores, n, use_rank):
    return boundaries(scores, n) if use_rank else (opportunity(scores, n), {}, None)


class Allocator:
    def __init__(self, mode, n, cal):
        require(mode in MODES and n > 0 and n % 2 == 0 and len(cal) == 84, "protocol")
        self.mode, self.n, self.b, self.i = mode, n, n // 2, 0
        self.bank = v.Gain()
        for r in cal:
            self.bank.release(v.features(r), v.changed(r), v.delta(r))
        x = tuple(raw(r, self.bank, mode)[0] for r in cal)
        self.cut, self.q, self.value = table(x, n, mode == "rank")
        self.waiting = deque()
        self.seq = []
        self.tie = np.random.default_rng(410005).permutation(n).tolist()
        self.pending = None

    def decide(self, row):
        require(
            self.pending is None
            and set(row) == {"moves", "legal", "short"}
            and self.i < self.n,
            "prefix only",
        )
        while self.waiting and self.waiting[0][0] <= self.i:
            _, p, y = self.waiting.popleft()
            self.bank.update(p, y)
        s, p = raw(row, self.bank, self.mode)
        left = self.n - self.i
        r = insert(self.seq, s, self.tie[self.i])
        score = float(self.q[self.i + 1][r - 1]) if self.mode == "rank" else s
        flag = buy(left, self.b, score, self.cut)
        ticket = dict(
            i=self.i,
            b=self.b,
            score=score,
            raw=s,
            rank=r,
            buy=flag,
            observed=self.bank.n,
            cutoff=None if self.b in (0, left) else float(self.cut[left, self.b]),
        )
        self.pending = (ticket.copy(), p, row["short"]["chosen_idx"])
        return ticket

    def finish(self, w, row, action):
        require(
            self.pending is not None
            and self.pending[0] == w
            and action in row["legal"],
            "unmatched action",
        )
        _, p, base = self.pending
        if w["buy"]:
            if self.mode in ("reopen", "rank"):
                self.waiting.append((2 * (self.i // 2 + 2), p, base != action))
            self.b -= 1
        else:
            require(base == action, "unfunded search")
        self.i += 1
        self.pending = None
        require(0 <= self.b <= self.n - self.i, "quota broken")
