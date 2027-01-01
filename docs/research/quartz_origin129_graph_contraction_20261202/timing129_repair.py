"""Matched actual cold-root timings with audit fingerprint off; stress separate."""

from checkpoint129 import *
import experiment129 as ex, runner129 as r
import collections as C, statistics as st, random


def run():
    ex.setup()
    plan = read(D / "PLAN129.json")
    ops = read(plan["panels"]["timing"]["path"])["openings"]
    roots = [("fresh", q["moves"]) for q in ops] + [
        ("stress", q["h"]) for q in read(D / "WITNESS129.json")["roots"]
    ]
    sides = {a: r.Side(a, "X1") for a in "EDT"}
    for s in sides.values():
        s.audit = False
    rng = random.Random(1299)
    rows = []
    try:
        for panel, h in roots:
            for b in [64, 128] if panel == "fresh" else [64]:
                ex.BUDGET = b
                # Warm inference/runtime for each root/budget, discarded identically.
                for a, s in sides.items():
                    s.reset()
                    s.step(h)
                for rep in range(3):
                    order = list(sides)
                    rng.shuffle(order)
                    zs = {}
                    for a in order:
                        s = sides[a]
                        s.reset()
                        z = s.step(h)
                        r.verify(z, h, C.OrderedDict(), None)
                        zs[a] = z
                    r.equal(zs["E"], zs["D"], False)
                    r.equal(zs["D"], zs["T"], False)
                    rows.append(
                        dict(panel=panel, h=h, budget=b, rep=rep, order=order, arms=zs)
                    )
    finally:
        for s in sides.values():
            s.close()
        ex.BUDGET = 64
    write(RUN / "TIMING129.json", rows)
    return audit()


def audit():
    rows = read(RUN / "TIMING129.json")
    groups = C.defaultdict(list)
    fresh = read(D / "OPEN_TIMING129.json")["openings"]
    stress = read(D / "WITNESS129.json")["roots"]
    expect = {
        (panel, tuple(h), b, rep)
        for panel, hs, bs in (
            ("fresh", [x["moves"] for x in fresh], [64, 128]),
            ("stress", [x["h"] for x in stress], [64]),
        )
        for h in hs
        for b in bs
        for rep in range(3)
    }
    assert (
        len(rows) == len(expect)
        and {(x["panel"], tuple(x["h"]), x["budget"], x["rep"]) for x in rows} == expect
    )
    for x in rows:
        ex.BUDGET = x["budget"]
        for a, z in x["arms"].items():
            r.verify(z, x["h"], C.OrderedDict(), None)
        r.equal(x["arms"]["E"], x["arms"]["D"], False)
        r.equal(x["arms"]["D"], x["arms"]["T"], False)
        groups[x["panel"] + "_" + str(x["budget"])].append(x)
    ex.BUDGET = 64
    out = {}
    for panel, rs in groups.items():
        nroots = len(set(tuple(x["h"]) for x in rs))
        assert len(rs) == nroots * 3
        per = {}
        for a in "EDT":
            zs = [x["arms"][a] for x in rs]
            rs0 = [r.get(z).get("contraction129") or {} for z in zs]
            cpu = [z["py_cpu_ms"] + z["srv_cpu_ms"] for z in zs]
            loop = [x.get("loop_ns", 0) / 1e6 for x in rs0]
            per[a] = dict(
                requests=len(zs),
                nn=sum(z["rows"] for z in zs),
                visits=sum(z["it"] for z in zs),
                cpu_ms=sum(cpu),
                cpu_median_ms=st.median(cpu),
                wall_ms=sum(z["wall_ms"] for z in zs),
                loop_ms=sum(loop),
                loop_median_ms=st.median(loop),
                contracted=sum(x.get("contracted", 0) for x in rs0),
                blocks=sum(len(x.get("blocks", [])) for x in rs0),
                avoided=sum(x.get("avoided_board_actions", 0) for x in rs0),
                checks=sum(x.get("checks", 0) for x in rs0),
            )
        assert (
            len({v["nn"] for v in per.values()})
            == len({v["visits"] for v in per.values()})
            == 1
        )
        contrasts = {}
        for a, b in (("D", "E"), ("T", "D"), ("T", "E")):
            contrasts[a + "__" + b] = {
                k: per[a][k] / per[b][k] if per[b][k] else None
                for k in ("cpu_ms", "wall_ms", "loop_ms")
            }
        out[panel] = dict(families=nroots, counts=per, ratios=contrasts)
    write(
        D / "TIMING_SUMMARY129.json",
        dict(
            panels=out,
            sha=sha(RUN / "TIMING129.json"),
            scope="135 actual timed requests, audit digest off; full trace still present; cold roots, stress historically selected not heldout population",
        ),
    )
    return read(D / "TIMING_SUMMARY129.json")


def default():
    ex.setup()
    ops = read(D / "OPEN_TIMING129.json")["openings"][:3]
    sides = {}
    try:
        for a, binary in (("old", ex.OLD), ("new", ex.NEW)):
            ex.setup(binary=binary)
            sides[a] = r.Side("F", "X1")
            sides[a].legacy = True
        rows = []
        for q in ops:
            zs = {}
            for a, s in sides.items():
                s.reset()
                zs[a] = s.step(q["moves"])
            r.equal(zs["old"], zs["new"], False)
            assert zs["old"]["rows"] == zs["new"]["rows"]
            rows.append(dict(h=q["moves"], arms=zs))
    finally:
        for s in sides.values():
            s.close()
    ex.setup()
    write(RUN / "DEFAULT129.json", rows)
    return audit_default()


def audit_default():
    rows = read(RUN / "DEFAULT129.json")
    for x in rows:
        a, b = x["arms"].values()  # JSON sorted keys; parity symmetric
        r.equal(a, b, False)
        assert a["rows"] == b["rows"]
        assert "contraction129" not in r.get(a) and "contraction129" not in r.get(b)
    out = dict(
        roots=len(rows),
        nn=sum(x["arms"]["old"]["rows"] for x in rows),
        sha=sha(RUN / "DEFAULT129.json"),
        scope="same old/new Origin128 request without contraction opt-in, no full default CI",
    )
    write(D / "DEFAULT_SUMMARY129.json", out)
    return out
