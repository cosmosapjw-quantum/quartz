from checkpoint137 import *
from experiment137 import (
    e,
    core,
    check,
    resident,
    acqu,
    behavior,
    outcome,
    replay,
    TECH,
    P,
)
from fit137 import rows, fit, summarize, fresh_out, lifetime_out
import collections as C, statistics

sys.path.insert(0, str(ROOT / "scripts/research"))
from quartz_mutation_harness_v7 import credit, propose, digest


def count(c):
    return C.Counter(
        receipts=1,
        nn=c["physical"],
        logical=c["logical133"],
        fresh=c["extra_queries"],
        bound_checks=c["bound_checks"],
        path_checks=c["path_checks"],
    )


def clean(o):
    return {k: v for k, v in o.items() if k not in ("cpu", "wall")}


def rollcheck(h, roll, ct):
    hh = h + [roll["move"]]
    for z, c in roll["receipts"]:
        assert e.terminal(hh) is None
        vv = replay(hh, z, "N", P["continuation_budget"], c)
        ct.update(count(vv))
        ct["continuation_receipts"] += 1
        hh = hh + [z["best"]]
    term = e.terminal(hh)
    assert hh == roll["history"] and term in (-1, 0)
    assert roll["wdl"] == (0 if term == 0 else 1 if (len(hh) - len(h)) % 2 else -1)


def prefix(z, n):
    r = resident(z)
    q = resident(n)
    assert r["key"] == q["key"] and r["certificate"] == q["certificate"]
    if r["certificate"]:
        assert behavior(z) == behavior(n)
        return False
    assert r["start"] == q["start"] and r["steps"][:4] == q["steps"][:4]
    return any(x["at"] == 4 for x in acqu(z))


def check_out(h, rs, rolls, out, b, ct, mems=None):
    assert set(rs) == set(out) == set(P["arms"])
    for a, (z, c) in rs.items():
        vv = replay(h, z, a, b, c, None if mems is None else mems[a])
        ct.update(count(vv))
        assert out[a] == outcome(z, vv, rolls[str(z["best"])]["wdl"], b)
        if a != "N" and mems is None:
            ct["prefix_checks"] += prefix(z, rs["N"][0])


def fixtures():
    ct = C.Counter()
    p = RUN / "leaf_fixture137.json"
    l = read(p)
    h = l["h"]
    assert h == P["fixtures"]["leaf"]
    check_out(h, l["results"], l["continuations"], l["outcomes"], 32, ct)
    for m, r in l["continuations"].items():
        assert int(m) == r["move"]
        rollcheck(h, r, ct)
    assert l["outcomes"]["N"]["nn"] == 30 and l["outcomes"]["L10"]["nn"] == 5
    mpath = RUN / "memory_fixture137.json"
    m = read(mpath)
    h = m["h"]
    assert h == P["fixtures"]["memory"] and m["start"] == h[:4]
    result = {}
    for a, x in m["results"].items():
        mem = {}
        v = x["variant"]
        z, c = x["first"]
        ct.update(count(replay(m["start"], z, v, 32, c, mem, x["spec"])))
        if x["reset"]:
            mem = {}
        zz, cc = x["second"]
        ct.update(count(replay(h, zz, v, 32, cc, mem, x["spec"])))
        rr = resident(zz)
        result[a] = dict(
            first_nn=z["ec"],
            second_nn=zz["ec"],
            first_paid=c.get("extra_queries", 0),
            first_logical=c.get("logical133", 0),
            second_paid=cc.get("extra_queries", 0),
            second_logical=cc.get("logical133", 0),
            move=zz["best"],
            cert=bool(
                rr["certificate"] or rr.get("proof130", {}).get("witness") is not None
            ),
            imports=rr.get("proof131", {}).get("imports", []),
            deleted=rr.get("memory137", {}).get("removed", []),
        )
    assert behavior(m["results"]["Mreset"]["second"][0]) == behavior(
        m["results"]["Mall"]["second"][0]
    )
    assert result["Mretain"]["second_nn"] == 5 and result["Nretain"]["second_nn"] == 7
    return dict(
        counts=dict(ct),
        leaf=l["outcomes"],
        memory=result,
        source_sha={"leaf": sha(p), "memory": sha(mpath)},
        scope="prior fixtures only, no prospective credit",
    )


def audit_panel(split, rs):
    s = read(D / f"SUMMARY_{split.upper()}137.json")
    raw = RUN / f"{split}137.jsonl"
    assert sha(raw) == s["raw_sha"]
    ss = summarize(rs)
    ss["raw_sha"] = s["raw_sha"]
    assert ss == s
    lookup = {r["family"]: r for r in P["panels"][split]}
    seen = set()
    ct = C.Counter()
    cases = []
    features = C.Counter()
    for r in rs:
        f = r["family"]
        h = r["h"]
        b = r["budget"]
        assert f not in seen and lookup[f]["moves"] == h and lookup[f]["budget"] == b
        seen.add(f)
        mem = {a: {} for a in P["arms"]}
        check_out(h, r["first"], r["roll1"], r["out1"], b, ct, mem)
        for a, (z, c) in r["first"].items():
            if a != "N":
                ct["prefix_checks"] += prefix(z, r["first"]["N"][0])
        for m, roll in r["roll1"].items():
            assert int(m) == roll["move"]
            rollcheck(h, roll, ct)
        hh = r["roll1"][str(r["first"]["N"][0]["best"])]["history"][: len(h) + 2]
        if e.terminal(hh) is None:
            assert r["h2"] == hh
            check_out(hh, r["retained"], r["roll2"], r["outret"], b, ct, mem)
            check_out(hh, r["reset"], r["roll2"], r["outreset"], b, ct)
            for m, roll in r["roll2"].items():
                assert int(m) == roll["move"]
                rollcheck(hh, roll, ct)
        else:
            assert r["h2"] is None and not r["retained"] and not r["reset"]
        for which, hx, zz, oo in [
            ("first", h, r["first"], r["out1"]),
            ("reset", r["h2"], r["reset"], r["outreset"]),
        ]:
            if not zz:
                continue
            for a in ("T137", "U137"):
                for q in acqu(zz[a][0]):
                    if "feature137" in q:
                        x = q["feature137"]
                        features[
                            (
                                a,
                                int(x["goal_cert"]),
                                int(x["any_cert"]),
                                int(not q["skipped"]),
                            )
                        ] += 1
            for a, x in oo.items():
                y = oo["N"]
                if a != "N" and any(
                    x[k] != y[k] for k in ("nn", "move", "wdl", "regret", "cert")
                ):
                    cases.append(
                        dict(
                            kind="fresh",
                            family=f,
                            h=hx,
                            arm=a,
                            base=clean(y),
                            buy=clean(x),
                        )
                    )
        for a, x in r["outret"].items():
            y = r["outreset"][a]
            if any(x[k] != y[k] for k in ("nn", "move", "wdl", "regret", "cert")):
                cases.append(
                    dict(
                        kind="memory",
                        family=f,
                        h=r["h2"],
                        arm=a,
                        base=clean(y),
                        buy=clean(x),
                        imports=resident(r["retained"][a][0])
                        .get("proof131", {})
                        .get("imports", []),
                    )
                )
    assert seen == set(lookup)
    return dict(
        counts=dict(ct), cases=cases, features={str(k): v for k, v in features.items()}
    )


def timing():
    s = read(D / "TIMING137.json")
    raw = RUN / "timing137.jsonl"
    assert sha(raw) == s["raw_sha"]
    ct = C.Counter()
    fam = {}
    sigs = {}
    for r in map(json.loads, raw.open()):
        f = r["family"]
        h = r["h"]
        b = r["budget"]
        rr = r["results"]
        for a, (z, c) in rr.items():
            vv = replay(h, z, a, b, c)
            ct.update(count(vv))
            assert core(z, True) == core(rr["B"][0], True)
            fam.setdefault(f, {}).setdefault(a, C.Counter()).update(vv)
        key = (f, tuple(h), b)
        sig = core(rr["B"][0], True)
        if r["repeat"] == 0:
            assert key not in sigs
            sigs[key] = sig
        else:
            assert sig == sigs[key]
    assert fam == s["families"]
    base = s["totals"]["B"]
    ratios = {
        a: {
            k: x.get(k, 0) / base[k]
            for k in (
                "cpu_ms",
                "wall_ms",
                "loop_cpu135",
                "planner_cpu",
                "seed_cpu",
                "probe_cpu",
            )
            if base.get(k, 0) > 0
        }
        for a, x in s["totals"].items()
    }
    return dict(counts=dict(ct), ratios=ratios)


def arena():
    aa = read(D / "ARENA137.json")
    out = {}
    for k, v in aa.items():
        a, b = k.split("__")
        raw = RUN / f"arena137_{a}_{b}.jsonl"
        assert sha(raw) == v["raw_sha"]
        tot = C.Counter()
        fam = {}
        for g in map(json.loads, raw.open()):
            h = g["start"].copy()
            mem = {a: {}, b: {}}
            ts = {a: C.Counter(), b: C.Counter()}
            for z in g["moves"]:
                who = g["black"] if len(h) % 2 == 0 else (b if g["black"] == a else a)
                assert who == z["arm"]
                # independently recompute all counters; no supplied aggregate accepted
                cc = e.verify(h, z, "W", 32, mem[who])
                cc.update(check(z, who))
                ts[who].update(cc)
                tot.update(count(cc))
                h = h + [z["best"]]
            term = e.terminal(h)
            assert term in (-1, 0)
            winner = (
                (g["black"] if len(h) % 2 else (b if g["black"] == a else a))
                if term == -1
                else None
            )
            assert (
                winner == g["winner"]
                and g["score"] == (0.5 if winner is None else float(winner == a))
                and ts == g["totals"]
            )
            f = fam.setdefault(
                g["family"],
                dict(scores=[], totals={a: C.Counter(), b: C.Counter()}, hist=[]),
            )
            f["scores"].append(g["score"])
            f["hist"].append(h)
            for x, t in ts.items():
                f["totals"][x].update(t)
            tot["games"] += 1
        assert len(fam) == 8 and tot["games"] == v["games"]
        for f, x in fam.items():
            q = v["families"][f]
            assert (
                len(x["scores"]) == 2
                and sum(x["scores"]) / 2 == q["score"]
                and x["totals"] == q["totals"]
                and (x["hist"][0] == x["hist"][1]) == q["trajectories_identical"]
            )
        out[k] = dict(
            counts=dict(tot),
            score=v["score"],
            totals=v["totals"],
            identical=sum(x["trajectories_identical"] for x in v["families"].values()),
        )
    return out


def run():
    f = fixtures()
    ca, ho = rows("calibration"), rows("holdout")
    model = read(D / "MODEL137.json")
    assert set(r["family"] for r in ca).isdisjoint(r["family"] for r in ho)
    assert all(model[k] == v for k, v in fit(ca).items()) and model[
        "calibration_sha"
    ] == sha(RUN / "calibration137.jsonl")
    c = audit_panel("calibration", ca)
    h = audit_panel("holdout", ho)
    t = timing()
    a = arena()
    w = read(D / "MATHHARNESS137.json")
    old = read(
        ROOT
        / "docs/research/quartz_origin136_causal_metacontrol_20261203/MATHHARNESS136.json"
    )
    assert w["bank"] == old["bank"] and w["seq136_proposal"] == old["seq136_proposal"]
    reg = dict(
        model=P["model_sha"],
        rule="free7-connect4",
        budgets=[32, 64],
        proof_cap=16,
        epoch=137,
        model_choice=model["choice"],
    )
    names = {"T137": "T", "U137": "U", "M0300": "M0300", "L10": "L10"}
    sigs = {digest([[r["h"], [clean(z) for z in fresh_out(r, "N")]] for r in ho]): "N"}
    alias = {}
    root = []
    for x, k in names.items():
        sig = digest([[r["h"], [clean(z) for z in fresh_out(r, x)]] for r in ho])
        if sig in sigs:
            alias[x] = sigs[sig]
            continue
        sigs[sig] = x
        for r in ho:
            states = [
                dict(state=str((r["h"], i)), a=clean(u), b=clean(v))
                for i, (u, v) in enumerate(zip(fresh_out(r, x), fresh_out(r, "N")))
            ]
            root.append(
                dict(family=r["family"], candidate=k, control="N", states=states)
            )
    if root:
        assert credit(w, "root_holdout", reg, root, sha(RUN / "holdout137.jsonl"))
        assert not credit(w, "root_holdout", reg, root, sha(RUN / "holdout137.jsonl"))
    # Primary memory effect uses the fixed prior policy M0300, not a post-hoc best arm.
    mem = [
        dict(
            family=r["family"],
            candidate="Resident",
            control="M0300",
            states=[
                dict(
                    state=str(r["h2"]),
                    a=clean(r["outret"]["M0300"]),
                    b=clean(r["outreset"]["M0300"]),
                )
            ],
        )
        for r in ho
        if r["h2"] is not None
    ]
    if mem:
        assert credit(
            w,
            "memory_holdout",
            dict(reg, comparison="retain-vs-reset-M0300"),
            mem,
            sha(RUN / "holdout137.jsonl"),
        )
    ti = read(D / "TIMING137.json")
    tech = [
        dict(family=f, candidate=x, control="B", a=z[x], b=z["B"])
        for f, z in ti["families"].items()
        for x in ("Q", "AQ")
    ]
    assert credit(w, "technical", dict(reg, budgets=[16, 32, 64]), tech, ti["raw_sha"])
    aa = read(D / "ARENA137.json")
    for k, z in aa.items():
        x, y = k.split("__")
        if y != "N" or x not in names:
            continue
        # Do not credit an exactly no-buy-equivalent arena.
        ar = [
            dict(
                family=f,
                candidate=names[x],
                control="N",
                a=v["totals"][x],
                b=v["totals"]["N"],
                score=v["score"],
            )
            for f, v in z["families"].items()
        ]
        if any(
            v["a"].get("logical133", 0) > 0
            or v["a"]["physical"] != v["b"]["physical"]
            or v["score"] != 0.5
            for v in ar
        ):
            assert credit(w, "arena", dict(reg, budgets=[32]), ar, z["raw_sha"])
    write(D / "MATHHARNESS137.json", w)
    result = dict(
        fixture=f,
        calibration=summarize(ca),
        holdout=summarize(ho),
        model=model,
        audit={"calibration": c, "holdout": h, "timing": t, "arena": a},
        aliases=alias,
        weight_before=w["seq137_proposal"]["events"][0]["prior"],
        weight_after=w["seq137_proposal"]["masses"],
        credited=len(w["seq137_proposal"]["credited"]),
        scope="paired fixed-history and exact ablation; WDL fixed finite policy not minimax; no A1 P2",
    )
    write(D / "AUDIT137.json", result)
    write(
        D / "NEXT_MUTATIONS137.json",
        dict(
            candidates=propose(w, result),
            source=sha(D / "AUDIT137.json"),
            scope="design priorities, not measured speed or posterior",
        ),
    )
    print(
        "COUNTS",
        json.dumps(
            {
                "fixture": f["counts"],
                "calibration": c["counts"],
                "holdout": h["counts"],
                "timing": t["counts"],
                "arena": {k: v["counts"] for k, v in a.items()},
            }
        ),
        flush=True,
    )
    print("HOLDOUT", json.dumps(result["holdout"]), flush=True)
    print(
        "CASES",
        json.dumps({"calibration": c["cases"], "holdout": h["cases"]})[:10000],
        flush=True,
    )
    print(
        "WEIGHTS",
        json.dumps(
            dict(
                before=result["weight_before"],
                after=result["weight_after"],
                credited=result["credited"],
                aliases=alias,
                ratios=t["ratios"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
