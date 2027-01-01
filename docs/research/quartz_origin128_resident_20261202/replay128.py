"""Frozen actual F/F trajectories, replay each policy on same reached black roots."""

from checkpoint128 import *
import experiment128 as ex, runner128 as r
import collections as C


def run():
    ex.setup()
    p = read(D / "PLAN128.json")
    v = p["panels"]["replay"]
    assert sha(v["path"]) == v["sha256"]
    sides = {"X": r.Side("F", "X1"), "Y": r.Side("F", "X1")}
    bank = []
    try:
        for op in read(v["path"])["openings"]:
            g = r.play(sides, op, True)
            r.verify_game(g, "F", "F")
            bank.append(g)
    finally:
        for s in sides.values():
            s.close()
    write(RUN / "REPLAY_BASE128.json", bank)
    sides = {a: r.Side(a, "X1") for a in ex.ARMS}
    rows = []
    try:
        for g in bank:
            for s in sides.values():
                s.reset()
            h = g["opening"]["moves"].copy()
            xs = []
            for z in g["moves"]:
                if z["side"] == "X":
                    out = {a: s.step(h) for a, s in sides.items()}
                    assert r.sem(out["F"]) == r.sem(z)
                    xs.append(dict(h=h.copy(), arms=out))
                h.append(z["best"])
            rows.append(dict(opening=g["opening"], roots=xs))
    finally:
        for s in sides.values():
            s.close()
    write(RUN / "REPLAY128.json", rows)
    return audit()


def audit():
    bank = read(RUN / "REPLAY_BASE128.json")
    rows = read(RUN / "REPLAY128.json")
    ct = {a: C.Counter() for a in ex.ARMS}
    assert len(rows) == len(bank) == 4
    for g, row in zip(bank, rows):
        r.verify_game(g, "F", "F")
        assert row["opening"] == g["opening"]
        h = g["opening"]["moves"].copy()
        roots = []
        for z in g["moves"]:
            if z["side"] == "X":
                roots.append(h.copy())
            h.append(z["best"])
        assert roots == [x["h"] for x in row["roots"]]
        st = {a: C.OrderedDict() for a in ex.ARMS}
        pr = {a: None for a in ex.ARMS}
        for x in row["roots"]:
            h = x["h"]
            w = x["arms"]["F"]
            for a, z in x["arms"].items():
                c, pr[a] = r.verify(z, h, st[a], pr[a])
                ct[a].update(c)
                ct[a]["same_F"] += z["best"] == w["best"]
                ct[a]["rows_saved_F"] += w["rows"] - z["rows"]
            e = x["arms"]["E"]
            assert r.sem(e) == r.sem(w)
            assert [(r.raw(i), r.out(i)) for i in e["memo126"]["events"]] == [
                (r.raw(i), r.out(i)) for i in w["memo126"]["events"]
            ]
    out = dict(
        counts={a: dict(v) for a, v in ct.items()},
        sha=sha(RUN / "REPLAY128.json"),
        baseline_sha=sha(RUN / "REPLAY_BASE128.json"),
        scope="actual fixed F/F black-turn trajectory; other policy recommendations do not alter trajectory, no counterfactual game utility claim",
    )
    write(D / "REPLAY_SUMMARY128.json", out)
    return out
