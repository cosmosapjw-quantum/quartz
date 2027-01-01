"""Non-anticipating pair rights. No future count, game identity or oracle in a ticket."""

from collections import deque
from statistics import fmean
import numpy as np
from .paid_product import c, v, require, FIELDS

MODES = ("first", "second", "coin", "u", "past", "fixed", "likelihood", "reentry")
ACTIVE = ("likelihood", "reentry")


def threshold(past, default):
    return fmean(past) if past else default


class Pair:
    def __init__(self, mode):
        require(mode in MODES, "policy")
        self.mode = mode
        self.i = self.b = 0
        self.pending = None
        self.bank = v.Gain()
        self.waiting = deque()
        self.acc = 0.0
        self.rng = np.random.default_rng(550005)
        cal = c.calibration()
        for x in cal:
            self.bank.release(v.features(x), v.changed(x), v.delta(x))
        self.cut = threshold([self.score(x)[0] for x in cal], 0.0)

    def score(self, row):
        s = c.uncertainty(row["short"])
        if self.mode in ("fixed", *ACTIVE):
            p = self.bank.forecast(v.features(row))
            return s * float(self.bank.w @ p), p
        return s, None

    def request(self, row):
        require(
            self.pending is None
            and set(row) == {"short", "moves", "legal"}
            and set(row["short"]) == set(FIELDS)
            and row["short"]["sims_total"] == 48
            and row["short"]["chosen_idx"] in row["legal"],
            "prefix",
        )
        c.uncertainty(row["short"])
        while self.waiting and self.waiting[0][0] <= self.i:
            _, p, y = self.waiting.popleft()
            if self.mode == "reentry":
                self.bank.update(p, y)
            else:
                self.bank.w *= p if y else 1 - p
                self.bank.w /= self.bank.w.sum()
                self.bank.n += 1
        s, p = self.score(row)
        cut = self.acc / self.i if self.mode == "past" and self.i else self.cut
        if self.i % 2 == 0:
            self.b = 1
            if self.mode in ("first", "second"):
                flag = self.mode == "first"
            elif self.mode == "coin":
                flag = bool(self.rng.integers(2))
            else:
                flag = s >= cut
        else:
            flag = bool(self.b)
        self.pending = (bool(flag), p, row["short"]["chosen_idx"], tuple(row["legal"]))
        self.acc += s
        return dict(
            i=self.i, b=self.b, score=s, buy=bool(flag), cut=cut, observed=self.bank.n
        )

    def finish(self, chosen):
        require(self.pending is not None, "unmatched release")
        paid, p, base, legal = self.pending
        require(chosen in legal and (paid or chosen == base), "unpaid feedback")
        if paid:
            self.b -= 1
            if self.mode in ACTIVE:
                self.waiting.append((2 * (self.i // 2 + 2), p, chosen != base))
        self.pending = None
        self.i += 1
        require(0 <= self.b <= self.i % 2, "overspend")
