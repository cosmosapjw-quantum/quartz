from checkpoint136 import *
from experiment136 import (
    e,
    core,
    check,
    resident,
    acqu,
    at,
    context,
    outcome,
    expected_arm,
    PAIRS,
    P,
    TECH,
)
from fit136 import rows, fit, summarize, diff, fammean, cell
import collections as C, statistics

sys.path.insert(0, str(ROOT / "scripts/research"))
from quartz_mutation_harness_v6 import credit, propose, digest


def verify(h, z, v, b, mem=None):
    ct = e.verify(h, z, "W", b, {} if mem is None else mem)
    ct.update(check(z, v))
    return ct


def counts(ct):
    return C.Counter(
        receipts=1,
        nn=ct["physical"],
        logical=ct["logical133"],
        fresh=ct["extra_queries"],
        bound_checks=ct["bound_checks"],
        path_checks=ct["path_checks"],
    )


def clean(o):
    return {k: v for k, v in o.items() if k not in ("cpu", "wall")}


def panel_audit(split, rs, code):
    summ = read(D / f"SUMMARY_{split.upper()}136.json")
    assert sha(RUN / f"{split}136.jsonl") == summ["raw_sha"]
    sc = summarize(rs)
    sc["raw_sha"] = summ["raw_sha"]
    assert sc == summ
    lookup = {r["family"]: r for r in P["panels"][split]}
    seen = set()
    previous = {}
    ct = C.Counter()
    cases = []
    association = C.Counter()
    for r in rs:
        f = r["family"]
        h = r["h"]
        b = r["budget"]
        p = lookup[f]
        assert (
            r["opening"] == p["moves"]
            and b == p["budget"]
            and (f, r["root_index"]) not in seen
        )
        seen.add((f, r["root_index"]))
        if r["root_index"] == 0:
            assert h == p["moves"]
        else:
            assert r["root_index"] == 1 and h == previous[f]
        rs0 = r["results"]
        out = r["outcomes"]
        assert set(rs0) == set(
            P["arms"] + ["N", "B"] + (["V", code] if split == "holdout" else [])
        )
        for a, (z, c) in rs0.items():
            vv = verify(h, z, a, b)
            assert dict(vv) == c, (split, f, h, a)
            ct.update(counts(vv))
            assert out[a] == outcome(
                z, vv, r["continuations"][str(z["best"])]["wdl"], b
            )
        assert core(rs0["F00"][0]) == core(rs0["N"][0]) and core(
            rs0["F11"][0], True
        ) == core(rs0["B"][0], True)
        actual = {
            a + "__" + bb + "__" + str(t): context(rs0[a][0], rs0[bb][0], t)
            for a, bb, t in PAIRS
        }
        assert actual == r["contexts"]
        ct["matched_contexts"] += sum(v["reached"] for v in actual.values())
        ct["planned_contexts"] += sum(v["planned"] for v in actual.values())
        if split == "holdout":
            expect = expected_arm(code, rs0["F00"][0])
            assert r["model_expected"] == expect and core(rs0[code][0]) == core(
                rs0[expect][0]
            )
        assert set(map(int, r["continuations"])) == {z["best"] for z, c in rs0.values()}
        for mm, roll in r["continuations"].items():
            m = int(mm)
            hh = h + [m]
            assert m == roll["move"]
            for z, c in roll["receipts"]:
                assert e.terminal(hh) is None
                vv = verify(hh, z, "N", P["continuation_budget"])
                assert dict(vv) == c
                ct.update(counts(vv))
                ct["continuation_receipts"] += 1
                hh = hh + [z["best"]]
            term = e.terminal(hh)
            assert hh == roll["history"] and term in (-1, 0)
            assert roll["wdl"] == (
                0 if term == 0 else 1 if (len(hh) - len(h)) % 2 else -1
            )
        previous[f] = r["continuations"][str(rs0["N"][0]["best"])]["history"][
            : len(h) + 2
        ]
        for a in P["arms"]:
            if a == "F00":
                continue
            v = out[a]
            base = out["F00"]
            if v["logical"] > 0:
                association[
                    (int(v["epistemic"] > 1e-12), int(v["y"] > base["y"] + 1e-12))
                ] += 1
            if (
                v["nn"] != base["nn"]
                or v["move"] != base["move"]
                or v["wdl"] != base["wdl"]
                or v["regret"] != base["regret"]
            ):
                cases.append(
                    dict(
                        split=split,
                        family=f,
                        h=h,
                        budget=b,
                        arm=a,
                        base=clean(base),
                        buy=clean(v),
                        slots=[
                            {
                                k: q.get(k)
                                for k in (
                                    "at",
                                    "need",
                                    "headroom",
                                    "path",
                                    "target",
                                    "goal",
                                    "pivot",
                                    "result",
                                    "regret_gain",
                                    "width_gain",
                                    "paid",
                                    "logical",
                                )
                            }
                            for q in acqu(rs0[a][0])
                            if not q["skipped"]
                        ],
                    )
                )
    assert {f for f, i in seen} == set(lookup)
    ct["states"] = len(rs)
    ct["families"] = len(lookup)
    ct["continuations"] = sum(len(r["continuations"]) for r in rs)
    return dict(ct), cases, {str(k): v for k, v in association.items()}


def audit_timing():
    s = read(D / "TIMING136.json")
    assert sha(RUN / "timing136.jsonl") == s["raw_sha"]
    tot = C.Counter()
    fam = {}
    signatures = {}
    for line in (RUN / "timing136.jsonl").open():
        r = json.loads(line)
        f = r["family"]
        h = r["h"]
        b = r["budget"]
        rep = r["repeat"]
        rr = r["results"]
        for a, (z, c) in rr.items():
            v = verify(h, z, a, b)
            assert dict(v) == c and core(z, True) == core(rr["B"][0], True)
            tot.update(counts(v))
            fam.setdefault(f, {}).setdefault(a, C.Counter()).update(v)
        key = (f, tuple(h), b)
        if rep == 0:
            assert key not in signatures
            signatures[key] = core(rr["B"][0], True)
        else:
            assert signatures[key] == core(rr["B"][0], True)
    assert fam == s["families"]
    return dict(tot)


def audit_arena(code):
    a = read(D / "ARENA136.json")
    out = {}
    for contrast, v in a.items():
        ca, cb = contrast.split("__")
        assert ca == code and cb in ("N", "B")
        raw = RUN / f"arena136_{ca}_{cb}.jsonl"
        assert sha(raw) == v["raw_sha"]
        tot = C.Counter()
        fam = {}
        for line in raw.open():
            g = json.loads(line)
            h = g["start"].copy()
            m = {ca: {}, cb: {}}
            ts = {ca: C.Counter(), cb: C.Counter()}
            for z in g["moves"]:
                who = (
                    g["black"] if len(h) % 2 == 0 else (cb if g["black"] == ca else ca)
                )
                assert z["arm"] == who
                ct = verify(h, z, who, 32, m[who])
                ts[who].update(ct)
                tot.update(counts(ct))
                h = h + [z["best"]]
            term = e.terminal(h)
            assert term in (-1, 0)
            winner = (
                (g["black"] if len(h) % 2 == 1 else (cb if g["black"] == ca else ca))
                if term == -1
                else None
            )
            assert (
                g["winner"] == winner
                and g["score"] == (0.5 if winner is None else float(winner == ca))
                and ts == g["totals"]
            )
            row = fam.setdefault(
                g["family"],
                dict(
                    scores=[], totals={ca: C.Counter(), cb: C.Counter()}, histories=[]
                ),
            )
            row["scores"].append(g["score"])
            row["histories"].append(h)
            for k, t in ts.items():
                row["totals"][k].update(t)
            tot["games"] += 1
        assert len(fam) == 8 and tot["games"] == v["games"]
        for f, r in fam.items():
            assert (
                len(r["scores"]) == 2
                and v["families"][f]["score"] == sum(r["scores"]) / 2
                and v["families"][f]["totals"] == r["totals"]
            )
            assert v["families"][f]["trajectories_identical"] == (
                r["histories"][0] == r["histories"][1]
            )
        out[contrast] = dict(tot)
    return out


def run():
    cal, hold = rows("calibration"), rows("holdout")
    model = read(D / "MODEL136.json")
    code = model["code"]
    assert {r["family"] for r in cal}.isdisjoint({r["family"] for r in hold})
    assert all(model[k] == v for k, v in fit(cal).items()) and model[
        "calibration_sha"
    ] == sha(RUN / "calibration136.jsonl")
    c, ca, cinfo = panel_audit("calibration", cal, code)
    h, ha, hinfo = panel_audit("holdout", hold, code)
    t = audit_timing()
    a = audit_arena(code)
    print("REPLAY136", c, h, t, a, flush=True)
    w = read(D / "MATHHARNESS136.json")
    old = read(
        ROOT
        / "docs/research/quartz_origin135_priced_metacontrol_20261203/MATHHARNESS135.json"
    )
    assert w["bank"] == old["bank"] and w["seq135_proposal"] == old["seq135_proposal"]
    reg = dict(
        model_sha=P["model_sha"],
        rule="free7-connect4",
        budgets=[32, 64],
        proof_cap=16,
        epoch=136,
        code=code,
    )
    by = C.defaultdict(list)
    for r in hold:
        by[r["family"]].append(r)
    aliases = {}
    used = {}
    eligible = []
    for x in P["arms"][1:] + [code]:
        # full deterministic scientific behavior/debit across entire cohort;
        # no extra weight for a candidate indistinguishable from another there.
        sig = digest([[r["h"], clean(r["outcomes"][x])] for r in hold])
        base = digest([[r["h"], clean(r["outcomes"]["F00"])] for r in hold])
        if sig == base:
            aliases[x] = "F00"
            continue
        if sig in used:
            aliases[x] = used[sig]
            continue
        used[sig] = x
        eligible.append(x)
    causal = [
        dict(
            family=f,
            candidate="M" if x == code else x,
            control="F00",
            states=[
                dict(
                    state=str(r["h"]),
                    buy=clean(r["outcomes"][x]),
                    skip=clean(r["outcomes"]["F00"]),
                )
                for r in rs
            ],
        )
        for f, rs in sorted(by.items())
        for x in eligible
    ]
    if causal:
        assert credit(w, "causal_holdout", reg, causal, sha(RUN / "holdout136.jsonl"))
        assert not credit(
            w, "causal_holdout", reg, causal, sha(RUN / "holdout136.jsonl")
        )
    ti = read(D / "TIMING136.json")
    tech = [
        dict(family=f, candidate=x, control="B", a=z[x], b=z["B"])
        for f, z in ti["families"].items()
        for x in ("K", "AK")
    ]
    assert credit(w, "technical", dict(reg, budgets=[16, 32, 64]), tech, ti["raw_sha"])
    arena = read(D / "ARENA136.json")
    v = arena[code + "__N"]
    ar = [
        dict(
            family=f,
            candidate="M",
            control="F00",
            a=z["totals"][code],
            b=z["totals"]["N"],
            score=z["score"],
        )
        for f, z in v["families"].items()
    ]
    # A fully no-buy model has no additional strength evidence; actual nonzero policy tested separately.
    if code != "M0000" and any(z["a"].get("logical133", 0) > 0 for z in ar):
        assert credit(w, "arena", dict(reg, budgets=[32]), ar, v["raw_sha"])
    write(D / "MATHHARNESS136.json", w)
    b = ti["totals"]["B"]
    ratios = {
        x: {
            k: z.get(k, 0) / b[k]
            for k in (
                "cpu_ms",
                "wall_ms",
                "loop_cpu135",
                "planner_cpu",
                "seed_cpu",
                "probe_cpu",
            )
            if b.get(k, 0) > 0
        }
        for x, z in ti["totals"].items()
    }
    result = dict(
        audited={"calibration": c, "holdout": h, "timing": t, "arena": a},
        calibration=summarize(cal),
        holdout=summarize(hold),
        model=model,
        nonidentical_cases=ca + ha,
        epistemic_positive_joint={"calibration": cinfo, "holdout": hinfo},
        semantic_aliases=aliases,
        technical_ratios=ratios,
        arena={
            k: {x: z[x] for x in ("games", "score", "totals")} for k, z in arena.items()
        },
        weight_before=w["seq136_proposal"]["events"][0]["prior"],
        weight_after=w["seq136_proposal"]["masses"],
        credited=len(w["seq136_proposal"]["credited"]),
        scope="controlled deterministic finite-policy effects; WDL continuation is not exact minimax; not A1 P2",
    )
    write(D / "AUDIT136.json", result)
    write(
        D / "NEXT_MUTATIONS136.json",
        dict(
            candidates=propose(w, result),
            source=sha(D / "AUDIT136.json"),
            scope="design priorities, not measured gain",
        ),
    )
    print("CASES", json.dumps(ca + ha), flush=True)
    print(
        "WEIGHTS",
        json.dumps(
            dict(
                before=result["weight_before"],
                after=result["weight_after"],
                credited=result["credited"],
                aliases=aliases,
                technical=ratios,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
