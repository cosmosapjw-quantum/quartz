"""Controller sees only the live prefix and a delayed, observed action indicator."""

import sys
from collections import deque
from pathlib import Path
import numpy as np

from . import paid_model as m, jan_rank as j
from .paid_leaf import N, require, t, inputs, play, run, MODELS

MODES = ("alternate", "legacy", "kt", "absolute", "rank", "likelihood", "reopen")


class Controller:
    def __init__(self, name, bank, cal):
        require(name in MODES, "arm")
        self.name, self.bank = name, bank
        self.legacy = j.Allocator("rank", N, cal) if name == "legacy" else None
        self.i, self.b, self.n = 0, N // 2, 0
        self.w = np.ones(28) / 28
        self.waiting = deque()
        self.seq = []
        self.tie = np.random.default_rng(410005).permutation(N).tolist()
        self.pending = None
        self.ranked = name in ("rank", "likelihood", "reopen")
        x = bank["kt" if name == "kt" else "neural"]
        self.cut, self.q, _ = j.table(tuple(x), N, self.ranked)

    def decide(self, row):
        require(
            set(row) == {"moves", "legal", "short"}
            and self.i < N
            and self.pending is None,
            "prefix only",
        )
        require(
            set(row["short"])
            == {
                "seed",
                "blocks",
                "gpu_blocks",
                "sims_total",
                "chosen_idx",
                "visit_probs",
                "root_value",
                "leaf_ply",
                "leaf_legal",
            },
            "fields",
        )
        while self.waiting and self.waiting[0][0] <= self.i:
            _, prob, outcome = self.waiting.popleft()
            self.w *= prob if outcome else 1 - prob
            self.w /= self.w.sum()
            self.n += 1
            if self.name == "reopen":
                self.w = j.v.share(self.w, self.n)
        bank = self.bank
        x = m.g.features(row, row["short"])
        keys = np.flatnonzero(x)
        require(len(keys) == 28, "relations")
        mu = (
            float(
                (
                    bank["2.weight"] @ np.tanh(bank["0.weight"] @ x + bank["0.bias"])
                    + bank["2.bias"]
                )[0]
            )
            + bank["delta"]
        )
        s = float(self.w @ bank["prob"][keys]) * mu
        if self.name == "kt":
            s = float(x @ bank["utility"]) / 28
        r = j.insert(self.seq, s, self.tie[self.i])
        z = float(self.q[self.i + 1][r - 1]) if self.ranked else s
        if self.name == "alternate":
            flag = self.i % 2 == 0
        elif self.legacy:
            ticket = self.legacy.decide(row)
            z, s, flag = ticket["score"], ticket["raw"], ticket["buy"]
        else:
            flag = j.buy(N - self.i, self.b, z, self.cut)
        self.pending = (
            row,
            bank["feedback"][keys],
            flag,
            ticket if self.legacy else None,
        )
        return dict(
            i=self.i,
            b=self.b,
            buy=flag,
            score=z,
            raw=s,
            n=self.legacy.bank.n if self.legacy else self.n,
        )

    def publish(self, chosen):
        row, prob, flag, ticket = self.pending
        base = row["short"]["chosen_idx"]
        require(
            chosen in row["legal"] if flag else chosen is None, "selective feedback"
        )
        if self.legacy:
            self.legacy.finish(ticket, row, chosen if flag else base)
        if flag:
            self.b -= 1
            if self.name in ("reopen", "likelihood"):
                self.waiting.append((2 * (self.i // 2 + 2), prob, chosen != base))
        self.i += 1
        self.pending = None
        require(0 <= self.b <= N - self.i, "quota")


def stream(sess, pool, listener, lane, size, model, log, smoke):
    bank = m.load(lane)
    cal = j.training()
    policies = {name: Controller(name, bank, cal) for name in MODES}
    count = 0
    for r in inputs(size, lane):
        i = r["i"]
        rows = {}
        for h in range(len(MODES)):
            name = MODES[(i + h) % len(MODES)]
            ctrl = policies[name]
            z = play(sess, pool, listener, lane, r, ctrl.decide)
            if z["offer"] is not None:
                ctrl.publish(z["actual"]["chosen_idx"] if z["buy"] else None)
            rows[name] = z
        count += int(z["offer"] is not None)
        require(all(v["offer"] == z["offer"] for v in rows.values()), "opportunity")
        t.log(log, dict(i=i, rows=rows))
        if count == N:
            break
    require(
        all(ctrl.i == N and ctrl.b == 0 for ctrl in policies.values()), "incomplete"
    )
    return dict(
        arrivals=i + 1,
        offers=count,
        policies=list(MODES),
        source=m.digest(Path(__file__)),
        checkpoint=m.digest(m.OUT / (m.g.family(lane) + ".pt")),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), 8, MODELS, stream)
