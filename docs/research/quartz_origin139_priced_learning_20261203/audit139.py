from checkpoint139 import *
from metrics139 import load, check, common, regret, group, sem, cpu, work
from train139 import rowcheck, key, load_net, bytes_net
from quartz_mutation_harness_v9 import credit, digest
import collections as C, statistics as st, math, torch
from x1139 import x, arms
from external139 import replay, pyspiel

P = read(D / "PLAN139.json")
GAMES = {
    "tictactoe": pyspiel.load_game("tic_tac_toe"),
    "hex5": pyspiel.load_game("hex(board_size=5,swap=False)"),
    "gravity_connect4": pyspiel.load_game("connect_four"),
}
counts = C.Counter()


def check_mem(q, prior, suffix, retain, lane, h):
    check(q)
    before = (
        {k[len(suffix) :]: v for k, v in prior.items() if k[: len(suffix)] == suffix}
        if retain
        else {}
    )
    if len(before) > 3000:
        before = {}
    assert q["memory_before"] == len(before)
    assert q["memory_removed"] == len(prior) - len(before)
    root = None
    if lane in GAMES:
        root = replay(GAMES[lane], h)
        assert not root.is_terminal() and list(root.legal_actions()) == q["legal"]
        counts["independent_rule_roots"] += 1
    for f in q["facts"]:
        k = tuple(f["suffix"])
        v = f["v"]
        assert k and k not in before
        if root is not None:
            s = root.clone()
            for m in k:
                a = int(m)
                assert not s.is_terminal() and a in s.legal_actions()
                s.apply_action(a)
            if f["terminal"]:
                assert s.is_terminal()
                assert int(s.returns()[(len(h) + len(k)) % 2]) == v
            else:
                assert not s.is_terminal()
                vs = [
                    -before[k + (str(a),)] if k + (str(a),) in before else None
                    for a in s.legal_actions()
                ]
                if v == 1:
                    assert 1 in vs
                else:
                    assert all(z is not None for z in vs) and max(vs) == v
            counts["independent_fact_replays"] += 1
        before[k] = v
    assert len(before) == q["memory_after"]
    assert [
        [-before[(m,)], -before[(m,)]] if (m,) in before else [-1, 1]
        for m in q["legal_debug"]
    ] == q["bounds"]
    counts["facts"] += len(q["facts"])
    return before


def generic():
    for sp in ("calibration", "holdout"):
        rows, man = load(sp)
        ms = {}
        first = {}
        opp = {}
        assert len(man["results"]) == 23 and all(
            x["status"] == "PASS" for x in man["results"]
        )
        for r in rows:
            l = r["lane"]
            k = (l, r["family"])
            h = r["history"]
            if r["type"] == "opponent":
                q = r["receipt"]
                check_mem(q, {}, (), False, l, h)
                opp[k] = q["best_debug"]
                counts[sp] += 1
                continue
            a = r["arms"]
            assert set(a) == set(P["search_arms"])
            common(list(a.values()))
            for i, j in P["parity"]:
                assert sem(a[i]) == sem(a[j])
                counts["parity_pairs"] += 1
            if r["type"] == "repeat":
                for q in a.values():
                    check_mem(q, {}, (), False, l, h)
                    counts[sp] += 1
                continue
            suffix = () if r["root"] == 0 else (first[k], opp[k])
            for arm, q in a.items():
                ms[k, arm] = check_mem(
                    q, ms.get((k, arm), {}), suffix, arm in ("M", "J"), l, h
                )
                counts[sp] += 1
            if r["root"] == 0:
                first[k] = a["B"]["best_debug"]
    for sp in ("train", "test"):
        rows, man = load(sp)
        assert len(man["results"]) == 23 and all(
            x["status"] == "PASS" for x in man["results"]
        )
        for r in rows:
            rowcheck(r)
            for q in [r["B"], r["J"]] + (
                [r["reference"]] if r["reference"] is not None else []
            ):
                check_mem(q, {}, (), False, r["lane"], r["history"])
                counts[sp] += 1
    nr, man = load("neural")
    assert len(man["results"]) == 46 and all(
        x["status"] == "PASS" for x in man["results"]
    )
    for r in nr:
        for a in ("B", "Q"):
            v = r["arms"][a]
            q = v["search"]
            assert abs(sum(v["prior"]) - 1) < 1e-5 and len(v["prior"]) == len(
                q["legal"]
            )
            check_mem(q, {}, (), False, r["lane"], r["history"])
            counts["neural"] += 1
    a, man = load("arena")
    assert len(man["results"]) == 23 and all(
        x["status"] == "PASS" for x in man["results"]
    )
    for g in a:
        start = g["initial_plies"]
        assert len(g["history"]) == start + len(g["moves"])
        assert g["terminal"] == (g["candidate_wdl"] is not None)
        for j, t in enumerate(g["moves"]):
            q = t["receipt"]
            h = g["history"][: start + j]
            assert q["best"] == g["history"][start + j]
            assert t["network"] == (
                "Q" if t["player"] == g["candidate_player"] else "B"
            )
            assert t["player"] == (1 if len(h) % 2 == 0 else -1)
            check_mem(q, {}, (), False, g["lane"], h)
            counts["arena"] += 1
    return nr, a


def x1():
    ct = C.Counter()

    def call(h, z, a, b, c, m=None, spec=""):
        x.replay(h, z, a, b, c, m, spec)
        ct["receipts"] += 1
        ct["nn"] += c.get("physical", 0)
        ct["fresh"] += c.get("extra_queries", 0)
        ct["logical"] += c.get("logical133", 0)

    f = read(RUN / "x1_leaf139.json")
    for r in f:
        h = r["h"]
        b = r["budget"]
        for a, (z, c) in r["results"].items():
            call(h, z, a, b, c)
            assert (
                x.outcome(z, c, r["continuations"][str(z["best"])]["wdl"], b)
                == r["outcomes"][a]
            )
        for k, v in r["continuations"].items():
            hh = h + [int(k)]
            for z, c in v["receipts"]:
                assert x.e.terminal(hh) is None
                call(hh, z, "N", x.P["continuation_budget"], c)
                hh.append(z["best"])
            term = x.e.terminal(hh)
            assert hh == v["history"] and term in (-1, 0)
            assert v["wdl"] == (0 if term == 0 else 1 if (len(hh) - len(h)) % 2 else -1)
    p = read(RUN / "x1_memory139.json")
    mems = {}
    for a, v in p["results"].items():
        m = {}
        z, c = v["first"]
        call(p["start"], z, "M0300", p["budget"], c, m, v["spec"])
        if v["reset"]:
            m = {}
        zz, cc = v["second"]
        call(p["h"], zz, "N", p["budget"], cc, m, v["spec"])
        assert cc.get("extra_queries", 0) == cc.get("logical133", 0) == 0
        mems[a] = zz["ec"]
    assert mems["Mretain"] == 5 and mems["Mall"] == mems["Mreset"] == 9
    return dict(
        counts=dict(ct),
        memory=mems,
        fixtures=[
            {
                "h": r["h"],
                "N": r["outcomes"]["N"]["nn"],
                "Z": r["outcomes"]["Z138"]["nn"],
            }
            for r in f
        ],
    )


def mean_group(d):
    b = C.defaultdict(list)
    for l, v in d.items():
        b[group(l)].append(v)
    return {k: st.mean(v) for k, v in sorted(b.items())}


def quality(nr, arena):
    t = read(D / "TRAIN139.json")
    v = read(D / "VALIDATE139.json")
    f = read(D / "FREEZE139.json")
    assert (
        sha(D / "TRAIN139.json") == f["train_sha"]
        and sha(D / "SELECTION139.json") == f["selection_sha"]
        and sha(RUN / "mcts_demo139") == f["binary_sha"]
    )
    assert t["model_hashes"] == f["model_hashes"] and len(t["model_hashes"]) == 92
    active = []
    alias = []
    change = {}
    for l, z in t["lanes"].items():
        changed = z["policy_changed"] + z["value_changed"] > 0
        diffs = []
        for s, ss in z["seeds"].items():
            assert (
                ss["B"]["init_sha"] == ss["Q"]["init_sha"]
                and ss["B"]["steps"] == ss["Q"]["steps"] == 32
            )
            for a in ("B", "Q"):
                p = RUN / "models" / l / s / (a + ".bin")
                assert (
                    sha(p)
                    == ss[a]["model_sha"]
                    == f["model_hashes"][str(p.relative_to(RUN))]
                )
                assert (
                    bytes_net(load_net(p, z["n_actions"]), z["n_actions"])
                    == p.read_bytes()
                )
            assert (ss["B"]["model_sha"] == ss["Q"]["model_sha"]) == not_changed(
                changed
            )
            diffs.append(
                (
                    v["lanes"][l]["seeds"][s]["B"]["loss"]
                    - v["lanes"][l]["seeds"][s]["Q"]["loss"]
                )
                / v["lanes"][l]["seeds"][s]["B"]["loss"]
            )
        (active if changed else alias).append(l)
        change[l] = st.mean(diffs)
    assert len(active) == 5 and len(alias) == 18
    # All exact roots: verify the teacher bounds and compare trained-model policy
    # regret and 32-visit decision regret, not proxy agreement.
    oracle = {
        (o["lane"], o["family"]): {int(k): z for k, z in o["values"].items()}
        for o in read(D / "EXTERNAL139.json")["oracles"]
    }
    tes, _ = load("test")
    labels = {(r["lane"], r["family"]): r for r in tes}
    ex = C.defaultdict(lambda: C.defaultdict(lambda: C.Counter()))
    for k, vals in oracle.items():
        r = labels[k]
        assert set(vals) == set(r["legal"])
        for q in (r["B"], r["J"], r["reference"]):
            for a, (lo, hi) in zip(q["legal"], q["bounds"]):
                assert lo <= vals[a] <= hi
            if q["certificate"]:
                assert vals[q["best"]] == max(vals.values())
        counts["oracle_teacher_receipts"] += 3
    for r in nr:
        k = (r["lane"], r["family"])
        if k not in oracle:
            continue
        vv = oracle[k]
        best = max(vv.values())
        for a in ("B", "Q"):
            p = r["arms"][a]
            q = p["search"]
            e = ex[r["lane"]][a]
            for m, (lo, hi) in zip(q["legal"], q["bounds"]):
                assert lo <= vv[m] <= hi
            e["n"] += 1
            e["optimal"] += int(vv[q["best"]] == best)
            e["decision_regret"] += best - vv[q["best"]]
            e["prior_regret"] += best - sum(
                z * vv[m] for z, m in zip(p["prior"], q["legal"])
            )
    # External finite proxy recommendation agreement, not oracle or strength.
    refs = [
        *read(D / "EXTERNAL139.json")["references"],
        *read(D / "RAPFI_EXTERNAL139.json")["rows"],
    ]
    refs = {
        (r["lane"], r["family"]): r
        for r in refs
        if r["status"] == "OK" and "values" not in r
    }
    finite = C.defaultdict(lambda: C.Counter())
    for r in nr:
        z = refs.get((r["lane"], r["family"]))
        if z is None:
            continue
        for a, p in r["arms"].items():
            q = p["search"]
            match = (
                q["best_debug"] == z["best_debug"]
                if "best_debug" in z
                else q["best"] == z.get("flat_action", z.get("best"))
            )
            finite[r["lane"]][a] += int(match)
            finite[r["lane"]]["n_" + a] += 1
    totals = C.Counter()
    a0 = C.Counter()
    a1 = C.Counter()
    pairs = C.defaultdict(list)
    per = C.defaultdict(C.Counter)
    for r in arena:
        l = r["lane"]
        w = r["candidate_wdl"]
        cat = (
            "censored"
            if w is None
            else "win"
            if w == 1
            else "loss"
            if w == -1
            else "draw"
        )
        for c in (totals, a0 if l in alias else a1, per[l]):
            c["games"] += 1
            c[cat] += 1
            c["plies"] += len(r["moves"])
        pairs[l, r["family"]].append(w)
    pair_scores = {}
    for l in t["lanes"]:
        pp = [v for (k, s), v in pairs.items() if k == l]
        assert len(pp) == 2 and all(len(v) == 2 for v in pp)
        pair_scores[l] = [sum((w + 1) / 2 for w in z) / 2 for z in pp if None not in z]
    return dict(
        active=active,
        alias=alias,
        relative_proxy_gain=change,
        active_macro=mean_group({l: change[l] for l in active}),
        exact={k: {a: dict(v) for a, v in z.items()} for k, z in ex.items()},
        external_finite={k: dict(v) for k, v in finite.items()},
        arena=dict(
            total=dict(totals),
            aliases=dict(a0),
            changed=dict(a1),
            per_lane={l: dict(c) for l, c in per.items()},
            complete_pair_scores=pair_scores,
        ),
        inference_parity=v["inference_parity"],
    )


def not_changed(x):
    return not x


def main():
    nr, a = generic()
    q = quality(nr, a)
    xx = x1()
    h = read(D / "SUMMARY_HOLDOUT139.json")["lanes"]
    sel = read(D / "SELECTION139.json")["choices"]
    technical = {
        a: mean_group(
            {l: math.log(v[b]["cost_ratio"] / v[a]["cost_ratio"]) for l, v in h.items()}
        )
        for a, b in (("F", "S"), ("J", "M"))
    }
    routed = mean_group(
        {
            l: -math.log(v[sel[l]]["cost_ratio"])
            - 0.25 * max(0, v[sel[l]]["regret_delta"]) / v[sel[l]]["roots"]
            for l, v in h.items()
        }
    )
    routes = {
        l: {
            "arm": sel[l],
            "ratio": h[l][sel[l]]["cost_ratio"],
            "regret_delta": h[l][sel[l]]["regret_delta"],
            "evals_B": h[l]["B"]["evals"],
            "evals_selected": h[l][sel[l]]["evals"],
        }
        for l in sel
    }
    w = read(D / "MATHHARNESS139.json")
    p = w["seq139_proposal"]
    before = p["masses"].copy()
    assert not p["events"]
    src = sha(D / "SUMMARY_HOLDOUT139.json")
    for arm, ref in (("F", "S"), ("J", "M")):
        assert credit(p, "semantic_paired_cost", arm, ref, technical[arm], src, 0.15)
    assert credit(p, "frozen_routing_cost", "L", "B", routed, src, 0.15)
    assert credit(
        p,
        "changed_teacher_proxy",
        "Distill",
        "B",
        q["active_macro"],
        sha(D / "VALIDATE139.json"),
        0.15,
    )
    assert not credit(
        p,
        "changed_teacher_proxy",
        "Distill",
        "B",
        q["active_macro"],
        sha(D / "VALIDATE139.json"),
        0.15,
    )
    assert sum(w["bank"].values()) == 16384
    out = dict(
        counts=dict(counts),
        total_generic_receipts=sum(
            counts[k]
            for k in ("calibration", "holdout", "train", "test", "neural", "arena")
        ),
        x1=xx,
        quality=q,
        technical=technical,
        technical_macro={
            a: math.exp(-st.mean(v.values())) for a, v in technical.items()
        },
        routing=routes,
        routing_macro=routed,
        weight_before=before,
        weight_after=p["masses"],
        credits=len(p["events"]),
        blocks=sum(e["n"] for e in p["events"]),
        scope="independent serialized memory and fact replay; OpenSpiel rule checker in TTT/Hex/C4; exact external C4 and finite exhaustive TTT/late Hex oracle; no universal game-rule certification. Cost ratios are descriptive actual measured total thread + child CPU/wall; proxy improvement not playing strength. No credit for alias lanes, calibration, censored arena or historical fixtures.",
    )
    write(D / "AUDIT139.json", out)
    write(D / "MATHHARNESS139.json", w)
    print(
        "AUDIT",
        out["total_generic_receipts"],
        counts,
        "X1",
        xx,
        "technical",
        out["technical_macro"],
        "routes",
        [(l, v) for l, v in routes.items() if v["arm"] != "B"],
        flush=True,
    )
    print("QUALITY", q, flush=True)
    print("WEIGHTS", before, p["masses"], flush=True)


if __name__ == "__main__":
    main()
