"""Matched actual high-budget roots and unchanged-default control."""

from checkpoint127 import *
import experiment127 as ex, runner127 as r
import numpy as np, collections as C


def board(h):
    b = np.zeros(49, dtype=np.int8)
    for i, m in enumerate(h):
        b[m] = 1 if i % 2 == 0 else -1
    return b


def high():
    r.setup()
    p = read(D / "PLAN127.json")
    v = p["panels"]["timing"]
    assert sha(v["path"]) == v["sha256"]
    sides = {a: r.Side127(a, "X1") for a in "GV"}
    out = []
    try:
        for op in read(v["path"])["openings"]:
            h = op["moves"]
            b = board(h)
            zs = {}
            for a, s in sides.items():
                s.reset()
                z = s.step(b, 1, h)
                r.verify_tt(z, h, a)
                assert z["best"] in np.flatnonzero(b == 0)
                assert z["rows"] == z["ec"] and z["rows"] <= 129
                if z["memo126"]["events"]:
                    assert r.raw(z["memo126"]["events"][0]) == r.expected_root(h, a)
                zs[a] = z
            out.append(dict(opening=op, arms=zs))
    finally:
        for s in sides.values():
            s.close()
    write(RUN / "HIGH127.json", out)
    return audit_high()


def audit_high():
    rows = read(RUN / "HIGH127.json")
    p = read(D / "PLAN127.json")
    assert [x["opening"] for x in rows] == read(p["panels"]["timing"]["path"])[
        "openings"
    ]
    ct = {a: C.Counter() for a in "GV"}
    same = C.Counter()
    for row in rows:
        h = row["opening"]["moves"]
        b = board(h)
        z, w = (row["arms"][a] for a in "GV")
        for a, v in row["arms"].items():
            assert (
                not v.get("server_restart")
                and v["rows"] == v["ec"] == len(v["memo126"]["events"]) <= 129
            )
            assert b[v["best"]] == 0
            if v["memo126"]["events"]:
                assert r.raw(v["memo126"]["events"][0]) == r.expected_root(h, a)
            ct[a].update(r.verify_tt(v, h, a))
            ct[a].update(
                requests=1,
                rows=v["rows"],
                visits=v["it"],
                cpu_ms=v["py_cpu_ms"] + v["srv_cpu_ms"],
            )
        same["roots"] += 1
        same["same_move"] += z["best"] == w["best"]
        same["same_root_tensor"] += r.raw(z["memo126"]["events"][0]) == r.raw(
            w["memo126"]["events"][0]
        )
        same["same_eval_sequence"] += [
            (r.raw(e), r.output(e)) for e in z["memo126"]["events"]
        ] == [(r.raw(e), r.output(e)) for e in w["memo126"]["events"]]
    out = dict(
        counts={a: dict(x) for a, x in ct.items()},
        comparison=dict(same),
        sha=sha(RUN / "HIGH127.json"),
        scope="6 independent FIX128 roots, actual NN trace and TT identity; not direct games or population performance",
    )
    write(D / "HIGH_SUMMARY127.json", out)
    return out


def default():
    r.setup()
    p = read(D / "PLAN127.json")
    ops = read(p["panels"]["timing"]["path"])["openings"][:3]
    # Use the exact previous binary, no tt127 request, and identical trace-only hook.
    sides = {}
    try:
        for a, binary in (("old", ex.OLD), ("new", ex.NEW)):
            ex.b.RUST_BINARY = str(binary)
            s = r.Side127("W", "X1")
            sides[a] = s
        rows = []
        for op in ops:
            h = op["moves"]
            b = board(h)
            out = {}
            for a, s in sides.items():
                s.reset()
                s.memo.begin(b, len(h))
                z = s.move(b, 1)
                z["memo126"] = s.memo.end()
                out[a] = z
            rows.append(dict(opening=op, arms=out))
    finally:
        for s in sides.values():
            s.close()
    write(RUN / "DEFAULT127.json", rows)
    return audit_default()


def audit_default():
    rows = read(RUN / "DEFAULT127.json")
    ct = C.Counter()
    for row in rows:
        a, b = (row["arms"][x] for x in ("old", "new"))
        for k in ("best", "it", "ec", "rows", "v", "stop"):
            assert a[k] == b[k]
        assert [(r.raw(e), r.output(e)) for e in a["memo126"]["events"]] == [
            (r.raw(e), r.output(e)) for e in b["memo126"]["events"]
        ]
        ra = (a.get("meta") or {}).get("reinvest114")
        rb = (b.get("meta") or {}).get("reinvest114")
        assert not (b.get("meta") or {}).get("tt127")
        if ra or rb:
            assert (
                ra
                and rb
                and ra["steps"] == rb["steps"]
                and ra["recommended_idx"] == rb["recommended_idx"]
            )

            def sem(v):
                return [
                    {k: x for k, x in p.items() if k != "elapsed_ns"}
                    for p in (v.get("decision117") or {}).get("proofs", [])
                ]

            assert sem(ra) == sem(rb)
        ct.update(roots=1, nn=a["rows"])
    out = dict(
        counts=dict(ct),
        sha=sha(RUN / "DEFAULT127.json"),
        scope="3 same-root old/new binaries without new opt-in; exact output/steps/proof parity; no full default CI",
    )
    write(D / "DEFAULT_SUMMARY127.json", out)
    return out
