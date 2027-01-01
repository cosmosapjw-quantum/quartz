"""Exact paired policy regret change over sound interval boxes; not final MCTS regret."""

from checkpoint149 import *
import torch, math, time
from collections import Counter

TOL = 1e-7


def box_delta(p, q, bs):
    assert len(p) == len(q) == len(bs)
    d = [a - b for a, b in zip(p, q)]
    return sum(x * (u if x >= 0 else l) for x, (l, u) in zip(d, bs)), sum(
        x * (l if x >= 0 else u) for x, (l, u) in zip(d, bs)
    )


def informative(bs):
    return max(l for l, u in bs) > min(u for l, u in bs)


def build_inner(rows, lane):
    from external149 import replay, pyspiel, minimax, c4

    games = {
        "tictactoe": pyspiel.load_game("tic_tac_toe"),
        "hex5": pyspiel.load_game("hex(board_size=5,swap=False)"),
        "gravity_connect4": pyspiel.load_game("connect_four"),
    }
    out = []
    for i, r in enumerate(rows):
        bs = [list(z) for z in r["teachers143"]["DV"]["bounds"]]
        old = [list(z) for z in bs]
        source = "verified_native_interval"
        elapsed = 0
        raw = None
        err = None
        if lane in games:
            s = replay(games[lane], r["history"])
            assert list(s.legal_actions()) == r["legal"]
            begin = time.monotonic_ns()
            if lane == "tictactoe" or lane == "hex5" and len(s.legal_actions()) <= 6:
                v = minimax(s)
                bs = [[int(x), int(x)] for x in v]
                source = "OpenSpiel exact minimax"
                elapsed = time.monotonic_ns() - begin
            elif lane == "gravity_connect4" and len(r["history"]) >= 28:
                try:
                    raw = c4(r)
                    assert raw["status"] == "OK"
                    bs = [[raw["values"][str(a)]] * 2 for a in r["legal"]]
                    source = "Pons exact WDL"
                except Exception as e:
                    err = repr(e)[:1000]
                    raw = None
                elapsed = time.monotonic_ns() - begin
        assert all(x <= l <= u <= y for (x, y), (l, u) in zip(old, bs))
        out.append(
            dict(
                family=r["family"],
                index=i,
                history=r["history"],
                legal=r["legal"],
                bounds=bs,
                native_bounds=old,
                source=source,
                informative=informative(bs),
                reference_wall_ns=elapsed,
                external=raw,
                error=err,
            )
        )
    return out


class Guard:
    def __init__(self, it, rows):
        self.rows = [r for r in rows if r["informative"]]
        self.indices = [r["index"] for r in self.rows]
        self.x = it[0][self.indices]
        self.mask = it[1][self.indices]
        self.legal = [r["legal"] for r in self.rows]
        self.bounds = [r["bounds"] for r in self.rows]
        self.counts = [Counter(r["legal"]) for r in self.rows]

    def prob(self, net):
        if not self.rows:
            return []
        with torch.no_grad():
            logits, _ = net(self.x)
            p = torch.softmax(logits.masked_fill(~self.mask, -1e9), 1).double()
        return [
            [float(p[i, a]) / self.counts[i][a] for a in r]
            for i, r in enumerate(self.legal)
        ]

    def compare(self, base, trial):
        if not self.rows:
            return dict(n=0, upper=0.0, lower=0.0, delta=[], families=[])
        ds = []
        upp = []
        low = []
        for p, q, bs in zip(base, trial, self.bounds):
            d = [x - y for x, y in zip(p, q)]
            assert abs(sum(d)) < 2e-6
            u, l = box_delta(p, q, bs)
            ds.append(d)
            upp.append(u)
            low.append(l)
        return dict(
            n=len(ds),
            upper=sum(upp) / len(ds),
            lower=sum(low) / len(ds),
            delta=ds,
            families=[r["family"] for r in self.rows],
        )


def test():
    p = [0.3, 0.7]
    q = [0.5, 0.5]
    u, l = box_delta(p, q, [(1, 1), (-1, 0)])
    assert u < 0 and l <= u
    u, l = box_delta(p, q, [(-1, 1), (-1, 1)])
    assert abs(u - 0.4) < 1e-12 and abs(l + 0.4) < 1e-12
    assert informative([(1, 1), (-1, 1)]) == False
    assert informative([(1, 1), (-1, -1)]) == True
    print("PASS actual decision-bound fixtures", flush=True)


if __name__ == "__main__":
    test()
