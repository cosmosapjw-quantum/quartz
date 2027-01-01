"""Actual target-occupancy baseline continuations and exact telescoping audit."""

from checkpoint123 import *
import experiment123 as ex, panel123 as p
from fractions import Fraction as F
import collections as C


def cost(z):
    return p.PRICE * z["rows"] + p.PROOF * p.queries(z)


def frac(x):
    return [x.numerator, x.denominator]


def q(x):
    return F(*x)


def games():
    f = RUN / "arena/B__X.jsonl"
    rows = [g for g in map(json.loads, f.open()) if g["x_black"]]
    return sorted(rows, key=lambda g: g["opening_id"])[:8]


def run():
    import numpy as np, torch

    ex.prepare()
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(ex.NEW)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    sides = {1: ex.b.Side(ex.SPECS["T"], "X1"), -1: ex.b.Side(ex.SPECS["X"], "X1")}
    memo = {}
    out = []

    def val(board, pl):
        if all(board):
            return F(0)
        key = (tuple(int(x) for x in board), pl)
        if key in memo:
            return q(memo[key]["value"])
        b = board.copy()
        z = sides[pl].move(b, pl)
        ex.audit(z, "T" if pl == 1 else "X")
        p.features(z, b, pl, "T" if pl == 1 else "X")
        m = z["best"]
        assert not b[m]
        b[m] = pl
        after = F(pl) if ex.b.winner_after(b, m, pl) else val(b, -pl)
        v = after - (cost(z) if pl == 1 else 0)
        memo[key] = dict(board=list(key[0]), player=pl, receipt=z, value=frac(v))
        return v

    try:
        for g in games():
            b = np.zeros(49, dtype=np.int8)
            for i, m in enumerate(map(int, g["opening_id"].split("_")[1:])):
                b[m] = 1 if i % 2 == 0 else -1
            baseline = val(b, 1)
            trace = []
            paid = F(0)
            win = 0
            for i, z in enumerate(g["moves"]):
                pl = 1 if i % 2 == 0 else -1
                m = z["best"]
                assert not b[m] and not win
                if pl == 1:
                    pre = val(b, 1)
                    paid += cost(z)
                    board = b.copy()
                    board[m] = 1
                    aft = F(1) if ex.b.winner_after(board, m, 1) else val(board, -1)
                    if not ex.b.winner_after(board, m, 1) and not all(board):
                        o = memo[(tuple(int(x) for x in board), -1)]["receipt"]
                        n = g["moves"][i + 1]
                        assert (o["best"], o["rows"], p.queries(o)) == (
                            n["best"],
                            n["rows"],
                            p.queries(n),
                        )
                    trace.append(
                        dict(
                            index=i,
                            base=frac(pre),
                            after=frac(aft),
                            cost=frac(cost(z)),
                            adv=frac(aft - cost(z) - pre),
                            move=m,
                        )
                    )
                b[m] = pl
                if ex.b.winner_after(b, m, pl):
                    win = pl
                    assert i == len(g["moves"]) - 1
            assert win or all(b)
            u = F(win) - paid
            adv = sum((q(x["adv"]) for x in trace), F(0))
            assert adv == u - baseline
            out.append(
                dict(
                    opening_id=g["opening_id"],
                    baseline=frac(baseline),
                    target=frac(u),
                    sum_adv=frac(adv),
                    trace=trace,
                )
            )
    finally:
        for s in sides.values():
            s.close()
    write(
        RUN / "TELESCOPE123.json",
        dict(
            games=out,
            states=list(memo.values()),
            source_sha=sha(RUN / "arena/B__X.jsonl"),
        ),
    )
    return audit()


def audit():
    data = read(RUN / "TELESCOPE123.json")
    assert data["source_sha"] == sha(RUN / "arena/B__X.jsonl")
    bank = {(tuple(r["board"]), r["player"]): r for r in data["states"]}
    assert len(bank) == len(data["states"])

    def value(board, pl):
        return F(0) if all(board) else q(bank[(tuple(board), pl)]["value"])

    for (board, pl), r in bank.items():
        b = list(board)
        z = r["receipt"]
        ex.audit(z, "T" if pl == 1 else "X")
        p.features(z, b, pl, "T" if pl == 1 else "X")
        m = z["best"]
        assert not b[m]
        b[m] = pl
        aft = F(pl) if ex.b.winner_after(b, m, pl) else value(b, -pl)
        assert q(r["value"]) == aft - (cost(z) if pl == 1 else 0)
    ct = C.Counter()
    total = F(0)
    for g, r in zip(games(), data["games"]):
        assert g["opening_id"] == r["opening_id"]
        b = [0] * 49
        for i, m in enumerate(map(int, g["opening_id"].split("_")[1:])):
            b[m] = 1 if i % 2 == 0 else -1
        base = value(b, 1)
        paid = F(0)
        ad = F(0)
        j = 0
        win = 0
        for i, z in enumerate(g["moves"]):
            pl = 1 if i % 2 == 0 else -1
            m = z["best"]
            assert not b[m] and not win
            if pl == 1:
                pre = value(b, 1)
                paid += cost(z)
                bb = b.copy()
                bb[m] = 1
                aft = F(1) if ex.b.winner_after(bb, m, 1) else value(bb, -1)
                a = aft - cost(z) - pre
                if not ex.b.winner_after(bb, m, 1) and not all(bb):
                    o = bank[(tuple(bb), -1)]["receipt"]
                    n = g["moves"][i + 1]
                    assert (o["best"], o["rows"], p.queries(o)) == (
                        n["best"],
                        n["rows"],
                        p.queries(n),
                    )
                assert r["trace"][j] == dict(
                    index=i,
                    base=frac(pre),
                    after=frac(aft),
                    cost=frac(cost(z)),
                    adv=frac(a),
                    move=m,
                )
                j += 1
                ad += a
                ct["own_turns"] += 1
                ct["negative_adv"] += a < 0
                ct["positive_adv"] += a > 0
            b[m] = pl
            if ex.b.winner_after(b, m, pl):
                win = pl
                assert i == len(g["moves"]) - 1
        assert win or all(b)
        assert j == len(r["trace"])
        u = F(win) - paid
        assert (q(r["baseline"]), q(r["target"]), q(r["sum_adv"])) == (
            base,
            u,
            ad,
        ) and ad == u - base
        total += ad
    assert len(data["games"]) == len(games()) == 8
    out = dict(
        games=len(games()),
        unique_actual_baseline_requests=len(bank),
        baseline_rows=sum(x["receipt"]["rows"] for x in bank.values()),
        baseline_proof_queries=sum(p.queries(x["receipt"]) for x in bank.values()),
        mean_actual_difference=float(total / len(games())),
        counts=dict(ct),
        raw_sha=sha(RUN / "TELESCOPE123.json"),
        scope="first8 sorted B/X black games, exact memoized baseline value replays at actual target states, fixed X opponent; no population generalization or target optimality",
    )
    write(D / "TELESCOPE_SUMMARY123.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(run()), flush=True)
