"""Read-only receipt replay against saved game and timing data."""

from experiment133 import *
from audit133 import audit
import math


def same(a, b):
    assert set(a) == set(b)
    for k in a:
        assert math.isclose(a[k], b[k], rel_tol=1e-12, abs_tol=1e-9), (k, a[k], b[k])


def one(g, arms):
    h = g["start"].copy()
    mem = {x: {} for x in arms}
    ct = {x: C.Counter() for x in arms}
    black = g["black"]
    for i, z in enumerate(g["moves"]):
        side = black if len(h) % 2 == 0 else next(k for k in arms if k != black)
        assert z["arm"] == side
        ct[side].update(verify(h, z, arms[side], 32, mem[side]))
        h.append(z["best"])
        if terminal(h) is not None:
            assert i == len(g["moves"]) - 1
    assert terminal(h) is not None
    winner = (
        (black if len(h) % 2 == 1 else next(k for k in arms if k != black))
        if terminal(h) == -1
        else None
    )
    assert g["winner"] == winner
    for x in arms:
        same(ct[x], g["totals"][x])
    return ct


def main():
    count = C.Counter()
    for split in ("dev", "arena"):
        sum0 = read(D / f"SUMMARY_{split.upper()}133.json")
        for a, b0 in plan["pairs"]:
            f = RUN / f"{split}_{a}_{b0}.jsonl"
            total = {a: C.Counter(), b0: C.Counter()}
            scores = []
            for line in f.open():
                g = json.loads(line)
                c = one(g, {a: a, b0: b0})
                for x in c:
                    total[x].update(c[x])
                scores.append(g["score"])
                assert g["score"] == (
                    0.5 if g["winner"] is None else float(g["winner"] == a)
                )
                count["games"] += 1
                count["direct_moves"] += len(g["moves"])
            ref = sum0[a + "__" + b0]
            assert ref["games"] == len(scores) and ref["score"] == sum(scores) / len(
                scores
            )
            for x in total:
                same(total[x], ref["totals"][x])
            for x in total:
                count.update(
                    {
                        k: total[x][k]
                        for k in (
                            "physical",
                            "visits",
                            "path_checks",
                            "bound_checks",
                            "extra_queries",
                            "logical133",
                            "prune_removed",
                        )
                    }
                )
        before = sha(D / f"AUDIT_{split.upper()}133.json")
        audit(split)
        assert sha(D / f"AUDIT_{split.upper()}133.json") == before
    for line in (RUN / "shadow_shadow.jsonl").open():
        g = json.loads(line)
        one(g, {"D0": "D", "D1": "D"})
        count["shadow_games"] += 1
        count["shadow_moves"] += len(g["moves"])
    for name in ("TIMING133.json", "REPRO133.json"):
        rows = read(RUN / name)
        mem = {}
        for q in rows:
            k = (q["family"], q["budget"], q["arm"])
            c = verify(
                q["h"], q["result"], q["arm"], q["budget"], mem.setdefault(k, {})
            )
            same(c, q["ct"])
            count["timing_rows"] += 1
    print("READBACK133", dict(count), flush=True)
    write(
        D / "READBACK133.json",
        dict(
            counts=count,
            scope="offline saved receipt replay, same independent verifier as live experiment; not fresh model evaluation",
        ),
    )


if __name__ == "__main__":
    main()
