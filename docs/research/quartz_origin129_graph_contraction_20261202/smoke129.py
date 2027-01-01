from checkpoint129 import *
import experiment129 as ex, runner129 as r
import collections as C, itertools


def witness():
    f = RUN128 / "arena/X1_C__F.jsonl"
    rows = []
    for gi, l in enumerate(f.open()):
        g = json.loads(l)
        h = g["opening"]["moves"].copy()
        for zi, z in enumerate(g["moves"]):
            ss = r.get(z).get("steps", [])
            if z["alias"] == "F":
                n = max(
                    (
                        len(list(gr))
                        for key, gr in itertools.groupby(
                            ss,
                            key=lambda s: (tuple(s["path"]), s["leaf_value"], s["nn"]),
                        )
                        if key[-1] == 0
                    ),
                    default=0,
                )
                if n >= 4:
                    rows.append(dict(h=h.copy(), repeat=n, game=gi, move=zi))
            h.append(z["best"])
    rows.sort(key=lambda x: (-x["repeat"], x["game"], x["move"]))
    out = []
    seen = set()
    for x in rows:
        if tuple(x["h"]) not in seen:
            out.append(x)
            seen.add(tuple(x["h"]))
    write(
        D / "WITNESS129.json",
        dict(
            source=str(f),
            sha=sha(f),
            roots=out[:4],
            scope="historical selected for contraction stress, not independent performance",
        ),
    )


def run():
    ex.setup()
    witness()
    op = read(D / "OPEN_DEV129.json")["openings"][0]
    out = {}
    for a, b in (("D", "E"), ("T", "D"), ("U", "R")):
        sides = {"X": r.Side(a, "X1"), "Y": r.Side(b, "X1")}
        try:
            gs = [r.play(sides, op, c) for c in (True, False)]
            for g in gs:
                r.verify_game(g, a, b)
            r.pair(*gs, a, b)
            out[a + "__" + b] = gs
        finally:
            for s in sides.values():
                s.close()
    write(RUN / "SMOKE129.json", out)
    # Actual long terminal-repeat root from previous F trajectory.
    rows = []
    ct = 0
    for q in read(D / "WITNESS129.json")["roots"]:
        h = q["h"]
        zs = {}
        for a in "EDT":
            s = r.Side(a, "X1")
            try:
                s.reset()
                z = s.step(h)
                r.verify(z, h, C.OrderedDict(), None)
                zs[a] = z
            finally:
                s.close()
        r.equal(zs["E"], zs["D"])
        r.equal(zs["D"], zs["T"])
        ct += r.get(zs["T"]).get("contraction129", {}).get("contracted", 0)
        rows.append(dict(root=q, arms=zs))
    assert ct > 0, "no actual interval contraction on stress roots"
    write(RUN / "WITNESS_RUN129.json", rows)
    print("SMOKE129 PASS contracted", ct, flush=True)


if __name__ == "__main__":
    run()
