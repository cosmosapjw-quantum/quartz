from checkpoint140 import *
from metrics140 import load, check140, common, regret, group, sem, cpu, work
from model140 import rowcheck, key
from quartz_mutation_harness_v10 import credit, digest
from external140 import replay, pyspiel
from x1140 import x, arms
import collections as C, statistics as st, math, struct, numpy as np

P = read(D / "PLAN140.json")
GAMES = {
    "tictactoe": pyspiel.load_game("tic_tac_toe"),
    "hex5": pyspiel.load_game("hex(board_size=5,swap=False)"),
    "gravity_connect4": pyspiel.load_game("connect_four"),
}
counts = C.Counter()


def receipt(q, l, h):
    check140(q)
    assert q["memory_before"] == q["memory_removed"] == 0
    root = None
    if l in GAMES:
        root = replay(GAMES[l], h)
        assert not root.is_terminal() and list(root.legal_actions()) == q["legal"]
        counts["independent_rule_roots"] += 1
    mem = {}
    for f in q["facts"]:
        k = tuple(f["suffix"])
        v = f["v"]
        assert k and k not in mem
        if root is not None:
            s = root.clone()
            for m in k:
                a = int(m)
                assert not s.is_terminal() and a in s.legal_actions()
                s.apply_action(a)
            if f["terminal"]:
                assert s.is_terminal() and int(s.returns()[(len(h) + len(k)) % 2]) == v
            else:
                assert not s.is_terminal()
                vals = [
                    -mem[k + (str(a),)] if k + (str(a),) in mem else None
                    for a in s.legal_actions()
                ]
                if v == 1:
                    assert 1 in vals
                else:
                    assert all(a is not None for a in vals) and max(vals) == v
            counts["independent_fact_replays"] += 1
        mem[k] = v
    assert len(mem) == q["memory_after"]
    assert [
        [-mem[(m,)], -mem[(m,)]] if (m,) in mem else [-1, 1] for m in q["legal_debug"]
    ] == q["bounds"]
    counts["facts"] += len(mem)


def by_lane(rows):
    b = C.defaultdict(list)
    for r in rows:
        b[r["lane"]].append(r)
    return b


def unique(rs, seen=None):
    seen = set() if seen is None else set(seen)
    a = []
    for r in rs:
        k = key(r)
        if k not in seen:
            a.append(r)
            seen.add(k)
    return a


def mean_group(d):
    b = C.defaultdict(list)
    for l, v in d.items():
        b[group(l)].append(v)
    return {k: st.mean(v) for k, v in sorted(b.items())}


def load_pass(split, n):
    rows, m = load(split)
    assert len(m["results"]) == n and all(x["status"] == "PASS" for x in m["results"])
    return rows


def pref(q):
    return [
        {k: v for k, v in x.items() if k not in ("thread_cpu_ns", "wall_ns")}
        for x in q["meta140"]
    ]


def scan():
    data = {}
    search = {}
    eps = read(D / "EPS140.json")["lanes"]
    stop = read(D / "STOP140.json")["lanes"]
    for sp, n in (("train", 64), ("calibration", 24), ("test", 24)):
        rows = load_pass(sp, 23)
        assert len(rows) == 23 * n
        data[sp] = by_lane(rows)
        for l, rs in data[sp].items():
            assert sorted(r["family"] for r in rs) == P[sp + "_seeds"]
            for r in rs:
                rowcheck(r)
                qs = (
                    [r["B"], r["J"]]
                    + ([r["reference"]] if r["reference"] is not None else [])
                    + list(r["extra"].values())
                )
                common(qs)
                for q in qs:
                    receipt(q, l, r["history"])
                    counts[sp] += 1
                if sp == "test":
                    b = r["B"]
                    v = r["extra"]["V"]
                    e = r["extra"]["E"]
                    f = r["extra"]["F"]
                    ref = r["reference"]
                    gate = stop[l]["choice"]
                    expected = next(
                        (
                            z
                            for z in b["meta140"]
                            if gate
                            and z["at"] == gate["slot"]
                            and z["share"] >= gate["share"]
                        ),
                        None,
                    )
                    assert (v["stop"] == "approximate_halt") == bool(expected)
                    assert v["stop_gate140"] == (
                        [gate["slot"], gate["share"]] if gate else None
                    )
                    if expected:
                        assert (
                            v["best_debug"] == expected["best_debug"]
                            and v["evals"] == expected["evals"]
                            and v["visits"] == expected["at"]
                        )
                        assert pref(v) == [
                            z for z in pref(b) if z["at"] <= expected["at"]
                        ]
                    else:
                        assert (
                            sem(b) == sem(v)
                            and pref(b) == pref(v)
                            and b["q_est"] == v["q_est"]
                        )
                    counts["runtime_prefix_checks"] += 1
                    q = search.setdefault(
                        l,
                        dict(
                            roots=0,
                            stops=0,
                            save=0,
                            missB=0,
                            missV=0,
                            missF=0,
                            missE=0,
                            match_EF=0,
                            semantic_EF=0,
                            hint_checks=0,
                            hint_skips=0,
                            hint_reads=0,
                            totals={
                                a: C.Counter() for a in ("B", "J", "F", "E", "V", "Ref")
                            },
                            log_EF=[],
                            log_VB=[],
                        ),
                    )
                    q["roots"] += 1
                    q["stops"] += bool(expected)
                    q["save"] += b["evals"] - v["evals"]
                    for a, x0 in (("B", b), ("V", v), ("F", f), ("E", e)):
                        q["miss" + a] += x0["best_debug"] != ref["best_debug"]
                    q["match_EF"] += e["best_debug"] == f["best_debug"]
                    q["semantic_EF"] += all(
                        e[k] == f[k]
                        for k in (
                            "best_debug",
                            "evals",
                            "visits",
                            "bounds",
                            "certificate",
                            "counts",
                            "empirical_value",
                            "q_est",
                        )
                    )
                    q["hint_checks"] += e["hint140"]["checks"]
                    q["hint_skips"] += e["hint140"]["skips"]
                    q["hint_reads"] += e["hint140"]["reads"]
                    for a, x0 in (
                        ("B", b),
                        ("J", r["J"]),
                        ("E", e),
                        ("F", f),
                        ("V", v),
                        ("Ref", ref),
                    ):
                        q["totals"][a].update(
                            dict(
                                evals=x0["evals"],
                                visits=x0["visits"],
                                cert=int(x0["certificate"]),
                                cpu=cpu(x0),
                                thread=x0["thread_cpu_ns"],
                                child=x0["child_cpu_ns"],
                                wall=x0["wall_ns"],
                                nodes=work(x0),
                                paid=x0["paid"]["nodes"],
                            )
                        )
                    q["log_EF"].append(
                        0.5
                        * (
                            math.log(e["wall_ns"] / f["wall_ns"])
                            + math.log(max(1, cpu(e)) / max(1, cpu(f)))
                        )
                    )
                    q["log_VB"].append(
                        0.5
                        * (
                            math.log(v["wall_ns"] / b["wall_ns"])
                            + math.log(max(1, cpu(v)) / max(1, cpu(b)))
                        )
                    )
    for l, rs in data["calibration"].items():
        er = []
        npair = 0
        for r in rs:
            a = [
                abs(u - v)
                for u, v in zip(r["B"]["q_est"], r["reference"]["q_est"])
                if u is not None and v is not None
            ]
            if a:
                er.append(max(a))
                npair += len(a)
        q = sorted(er)[max(0, math.ceil(0.9 * len(er)) - 1)] if er else 2.0
        assert (
            q == eps[l]["epsilon"]
            and len(er) == eps[l]["roots"]
            and npair == eps[l]["shared_visited"]
        )
        opts = []
        base = sum(r["B"]["best_debug"] != r["reference"]["best_debug"] for r in rs)
        for t in P["stop_slots"]:
            for s in P["stop_shares"]:
                ns = sv = miss = 0
                for r in rs:
                    b = r["B"]
                    ref = r["reference"]
                    x0 = next(
                        (v for v in b["meta140"] if v["at"] == t and v["share"] >= s),
                        None,
                    )
                    if x0:
                        ns += 1
                        sv += b["evals"] - x0["evals"]
                        miss += x0["best_debug"] != ref["best_debug"]
                    else:
                        miss += b["best_debug"] != ref["best_debug"]
                opts.append(
                    dict(
                        slot=t,
                        share=s,
                        stops=ns,
                        saved=sv,
                        miss=miss,
                        base_miss=base,
                        eligible=ns >= 4 and sv > 0 and miss <= base,
                    )
                )
        good = [v for v in opts if v["eligible"]]
        chosen = (
            max(good, key=lambda z: (z["saved"], -z["miss"], z["share"], -z["slot"]))
            if good
            else None
        )
        assert opts == stop[l]["candidates"] and chosen == stop[l]["choice"]
    for l, q in search.items():
        q["cost_EF"] = math.exp(st.mean(q.pop("log_EF")))
        q["cost_VB"] = math.exp(st.mean(q.pop("log_VB")))
    return data, search


def independent_target(r, a, ep):
    p = np.array(r["p"], dtype=np.float64)
    q = np.array(r["q"], dtype=np.float64)
    vb = r["value_b"]
    vq = r["value_q"]
    if a in ("B", "W0"):
        return p, vb, 0
    if a in ("A25", "A50", "A100", "W50"):
        z = {"A25": 0.25, "A50": 0.5, "A100": 1.0, "W50": 0.5}[a]
        return (
            (p if np.max(np.abs(p - q)) <= 1e-7 else (1 - z) * p + z * q),
            vb if abs(vb - vq) <= 1e-7 else (1 - z) * vb + z * vq,
            0,
        )
    ids = np.flatnonzero(p > 0)
    mu = r["B"]["q_est"]
    if (
        len(ids) <= 1
        or any(mu[i] is None for i in ids)
        or max(mu[i] for i in ids) - min(mu[i] for i in ids) < 1e-8
    ):
        return p, vb, 0
    vals = np.array([mu[i] for i in ids])
    z = np.zeros_like(p)
    z[ids] = p[ids] * np.exp(0.5 * (vals - max(vals)))
    z /= z.sum()
    pn = p / p.sum()
    lb = np.dot((z - pn)[ids], vals) - ep * np.abs(z - pn).sum()
    return (p if a == "C" and lb <= 1e-8 else z), vb, float(lb)


def numpy_forward(path, n, rs):
    raw = path.read_bytes()
    assert raw[:8] == b"QZ139MLP" and struct.unpack("<III", raw[8:20]) == (256, 32, n)
    z = np.frombuffer(raw[20:], dtype="<f4").astype(np.float64)
    i = 0

    def take(shape):
        nonlocal i
        k = math.prod(shape)
        a = z[i : i + k].reshape(shape)
        i += k
        return a

    w = take((32, 256))
    b = take((32,))
    wp = take((n, 32))
    bp = take((n,))
    wv = take((1, 32))
    bv = take((1,))
    assert i == len(z)
    x = np.array([r["x"] for r in rs])
    h = np.maximum(0, x @ w.T + b)
    logits = h @ wp.T + bp
    vs = np.tanh(h @ wv.T + bv).reshape(-1)
    prob = []
    ce = mse = 0.0
    for i, r in enumerate(rs):
        legal = np.array(r["legal"])
        ids = np.unique(legal)
        z = logits[i, ids]
        z = z - np.max(z)
        lp = z - np.log(np.exp(z).sum())
        idx = {a: k for k, a in enumerate(ids)}
        c = C.Counter(r["legal"])
        prob.append([float(np.exp(lp[idx[a]])) / c[a] for a in legal])
        ce -= sum(p * lp[idx[a]] for a, p in zip(legal, r["reference"]["empirical"]))
        mse += (vs[i] - r["reference"]["empirical_value"]) ** 2
    n0 = len(rs)
    return (
        dict(loss=float((ce + mse) / n0), ce=float(ce / n0), mse=float(mse / n0)),
        prob,
        vs,
    )


def quality(data, nr, arena, arena_v):
    t = read(D / "TRAIN140.json")
    v = read(D / "VALIDATE140.json")
    sel = read(D / "SELECTION140.json")
    f = read(D / "FREEZE140.json")
    assert f["binary_sha"] == sha(RUN / "mcts_demo140") and all(
        sha(D / (k + ".json")) == h for k, h in f["sources"].items()
    )
    assert len(f["model_hashes"]) == 414 and f["model_hashes"] == t["model_hashes"]
    for p, h in f["model_hashes"].items():
        assert sha(RUN / p) == h
    alias = {}
    gain = {}
    active = {}
    nmap = {(r["lane"], r["_opt"], r["family"]): r for r in nr}
    selected = []
    exact_rows = {}
    for l, z in t["lanes"].items():
        tr = unique(data["train"][l])
        cal = unique(data["calibration"][l], {key(r) for r in tr})
        te = unique(
            data["test"][l], {key(r) for r in data["train"][l] + data["calibration"][l]}
        )
        assert (
            len(tr) == z["rows"]
            and len(cal) == z["calibration"]
            and len(te) == v["lanes"][l]["test"]
        )
        assert len(te) == len({key(r) for r in te})
        for r in te:
            exact_rows[l, r["family"]] = r
        ep = z["eps"]
        n = z["n_actions"]
        for a in P["arms"]:
            q = [independent_target(r, a, ep) for r in tr]
            assert all(np.min(p) >= 0 and abs(p.sum() - 1) < 1e-6 for p, v0, lb in q)
            policy = sum(
                np.max(np.abs(p - np.array(r["p"]))) > 1e-6
                for r, (p, v0, lb) in zip(tr, q)
            )
            val = sum(abs(v0 - r["value_b"]) > 1e-6 for r, (p, v0, lb) in zip(tr, q))
            pos = sum(lb > 1e-8 for p, v0, lb in q)
            assert (policy, val, pos) == tuple(
                z["targets"][a][k] for k in ("policy", "value", "positive_proxy_lower")
            )
            counts["teacher_target_checks"] += len(q)
        diffs = {a: [] for a in P["eligible"]}
        g = {a: [] for a in P["arms"] + ["Q", "W50vsW0", "CvsG"]}
        aliases = {}
        chosen = sel["lanes"][l]["choice"]
        if chosen != "B":
            selected.append(l)
        for seed in P["optimizer_seeds"]:
            ss = z["seeds"][str(seed)]
            vv = v["lanes"][l]["seeds"][str(seed)]
            d = RUN / "models" / l / str(seed)
            assert len({x["init_sha"] for x in ss.values()}) == 1 and all(
                x["steps"] == 32 for x in ss.values()
            )
            assert sha(d / "Q.bin") == sha(d / (chosen + ".bin"))
            for a in P["arms"] + ["Q"]:
                p = d / (a + ".bin")
                if a != "Q":
                    assert sha(p) == ss[a]["model_sha"]
                m, pr, vals = numpy_forward(p, n, te)
                assert all(abs(m[k] - vv[a][k]) < 2e-5 for k in m), (
                    l,
                    seed,
                    a,
                    m,
                    vv[a],
                )
                counts["independent_model_loss_checks"] += 1
                if a != "Q":
                    m0, _, _ = numpy_forward(p, n, cal)
                    assert all(abs(m0[k] - ss[a]["calibration"][k]) < 2e-5 for k in m0)
                    counts["independent_calibration_loss_checks"] += 1
                if a in ("B", "Q"):
                    for r, p0, val in zip(te, pr, vals):
                        nn = nmap[l, seed, r["family"]]["arms"][a]
                        assert (
                            np.allclose(p0, nn["prior"], atol=2e-6, rtol=1e-4)
                            and abs(val - nn["value"]) < 2e-5
                        )
                        counts["numpy_native_inference_checks"] += 1
                g[a].append((vv["B"]["loss"] - vv[a]["loss"]) / vv["B"]["loss"])
            for a in P["eligible"]:
                diffs[a].append(
                    (ss["B"]["calibration"]["loss"] - ss[a]["calibration"]["loss"])
                    / ss["B"]["calibration"]["loss"]
                )
            g["W50vsW0"].append(
                (vv["W0"]["loss"] - vv["W50"]["loss"]) / vv["W0"]["loss"]
            )
            g["CvsG"].append((vv["G"]["loss"] - vv["C"]["loss"]) / vv["G"]["loss"])
        good = [a for a, ds in diffs.items() if min(ds) >= 0.01]
        assert (max(good, key=lambda a: st.mean(diffs[a])) if good else "B") == chosen
        assert diffs == sel["lanes"][l]["gains"]
        for a in g:
            ref = "W0" if a == "W50vsW0" else "G" if a == "CvsG" else "B"
            a0 = "W50" if a == "W50vsW0" else "C" if a == "CvsG" else a
            aliases[a] = all(
                sha(RUN / "models" / l / str(s) / (a0 + ".bin"))
                == sha(RUN / "models" / l / str(s) / (ref + ".bin"))
                for s in P["optimizer_seeds"]
            )
        gain[l] = {a: st.mean(ds) for a, ds in g.items()}
        alias[l] = aliases
    for a in ("A25", "A50", "A100", "W0", "W50vsW0", "G", "CvsG", "Q"):
        active[a] = [l for l in gain if not alias[l][a]]
    oracle = {
        (z["lane"], z["family"]): {int(k): a for k, a in z["values"].items()}
        for z in read(D / "EXTERNAL140.json")["oracles"]
    }
    search_exact = C.defaultdict(lambda: C.defaultdict(C.Counter))
    nn_exact = C.defaultdict(lambda: C.defaultdict(C.Counter))
    all_test = {(r["lane"], r["family"]): r for rs in data["test"].values() for r in rs}
    for k, vs in oracle.items():
        r = all_test[k]
        assert set(vs) == set(r["legal"])
        best = max(vs.values())
        for a, q in [
            ("B", r["B"]),
            ("J", r["J"]),
            ("Ref", r["reference"]),
            *r["extra"].items(),
        ]:
            for m, (lo, hi) in zip(q["legal"], q["bounds"]):
                assert lo <= vs[m] <= hi
            if q["certificate"]:
                assert vs[q["best"]] == best
            z = search_exact[k[0]][a]
            z["n"] += 1
            z["optimal"] += vs[q["best"]] == best
            z["regret"] += best - vs[q["best"]]
            counts["oracle_search_receipts"] += 1
        if k not in exact_rows:
            continue
        for seed in P["optimizer_seeds"]:
            r = nmap[k[0], seed, k[1]]
            for a, nn in r["arms"].items():
                q = nn["search"]
                for m, (lo, hi) in zip(q["legal"], q["bounds"]):
                    assert lo <= vs[m] <= hi
                z = nn_exact[k[0]][a]
                z["n"] += 1
                z["optimal"] += vs[q["best"]] == best
                z["regret"] += best - vs[q["best"]]
                z["prior_regret"] += best - sum(
                    x * vs[m] for x, m in zip(nn["prior"], q["legal"])
                )

    def games(rs, kind):
        totals = C.Counter()
        active0 = C.Counter()
        per = C.defaultdict(C.Counter)
        pairs = C.defaultdict(list)
        moves = C.defaultdict(lambda: C.defaultdict(C.Counter))
        gates = read(D / "STOP140.json")["lanes"]
        for r in rs:
            l = r["lane"]
            on = l in selected if kind == "arena" else gates[l]["choice"] is not None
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
            for z in (totals, per[l], active0 if on else C.Counter()):
                z["games"] += 1
                z[cat] += 1
                z["plies"] += len(r["moves"])
            pairs[l, r["_opt"], r["family"]].append(w)
            for z in r["moves"]:
                q = z["receipt"]
                a = z["network"]
                moves[l][a].update(
                    dict(
                        moves=1,
                        evals=q["evals"],
                        cpu=cpu(q),
                        stops=int(q["stop"] == "approximate_halt"),
                    )
                )
        scores = {l: [] for l in t["lanes"]}
        for (l, s, f), vs in pairs.items():
            assert len(vs) == 2
            if None not in vs:
                scores[l].append(sum((w + 1) / 2 for w in vs) / 2)
        return dict(
            total=dict(totals),
            active=dict(active0),
            per_lane={l: dict(v) for l, v in per.items()},
            move_cost={l: {a: dict(q) for a, q in z.items()} for l, z in moves.items()},
            complete_pair_scores=scores,
        )

    return dict(
        active=active,
        aliases=alias,
        gains=gain,
        selected=selected,
        search_exact={
            k: {a: dict(z) for a, z in v.items()} for k, v in search_exact.items()
        },
        neural_exact={
            k: {a: dict(z) for a, z in v.items()} for k, v in nn_exact.items()
        },
        arena=games(arena, "arena"),
        arena_v=games(arena_v, "arena_v"),
        inference_parity=counts["numpy_native_inference_checks"],
    )


def additional():
    nr = load_pass("neural", 46)
    a = load_pass("arena", 46)
    av = load_pass("arena_v", 23)
    for r in nr:
        for nn in r["arms"].values():
            q = nn["search"]
            assert abs(sum(nn["prior"]) - 1) < 1e-5 and len(nn["prior"]) == len(
                q["legal"]
            )
            receipt(q, r["lane"], r["history"])
            counts["neural"] += 1
    for sp, rs in (("arena", a), ("arena_v", av)):
        for g in rs:
            start = g["initial_plies"]
            assert len(g["history"]) == start + len(g["moves"]) and g["terminal"] == (
                g["candidate_wdl"] is not None
            )
            for j, z in enumerate(g["moves"]):
                q = z["receipt"]
                h = g["history"][: start + j]
                assert q["best"] == g["history"][start + j]
                assert z["network"] == (
                    "Q" if z["player"] == g["candidate_player"] else "B"
                ) and z["player"] == (1 if len(h) % 2 == 0 else -1)
                receipt(q, g["lane"], h)
                counts[sp] += 1
    return nr, a, av


def x1():
    ct = C.Counter()

    def call(h, z, a, b, c, m=None, spec=""):
        x.replay(h, z, a, b, c, m, spec)
        ct["receipts"] += 1
        ct["nn"] += c.get("physical", 0)
        ct["fresh"] += c.get("extra_queries", 0)
        ct["logical"] += c.get("logical133", 0)

    f = read(RUN / "x1_leaf140.json")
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
    p = read(RUN / "x1_memory140.json")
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


def main():
    data, s = scan()
    nr, a, av = additional()
    q = quality(data, nr, a, av)
    xx = x1()
    w = read(D / "MATHHARNESS140.json")
    p = w["seq140_proposal"]
    before = p["masses"].copy()
    assert not p["events"]
    src = sha(D / "RUN_TEST140.json")
    valsrc = sha(D / "VALIDATE140.json")
    # For E credit only entire lanes with matched decision, counts and facts.
    # Fixed execution order is a timing confound, so small descriptive scale.
    eb = mean_group(
        {
            l: -math.log(z["cost_EF"])
            for l, z in s.items()
            if z["semantic_EF"] == z["roots"]
        }
    )
    if eb:
        assert credit(p, "matched_descriptive_cost", "E", "F", eb, src, 0.3)
    vb = mean_group(
        {
            l: (
                -max(0, z["missV"] - z["missB"]) / z["roots"]
                if z["missV"] > z["missB"]
                else math.log(
                    z["totals"]["B"]["evals"] / max(1, z["totals"]["V"]["evals"])
                )
            )
            for l, z in s.items()
            if z["stops"]
        }
    )
    if vb:
        assert credit(p, "runtime_reference_proxy", "V", "B", vb, src)
    blocks = {}
    for a in ("A25", "A50", "A100", "W0", "W50vsW0", "G", "CvsG"):
        b = mean_group({l: q["gains"][l][a] for l in q["active"][a]})
        if not b:
            continue
        k = "W50" if a == "W50vsW0" else "C" if a == "CvsG" else a
        ref = "W0" if a == "W50vsW0" else "G" if a == "CvsG" else "B"
        typ = (
            "weighted_teacher_proxy"
            if a in ("W0", "W50vsW0")
            else "approx_gate_increment"
            if a == "CvsG"
            else "natural_teacher_proxy"
        )
        assert credit(p, typ, k, ref, b, valsrc)
        blocks[a] = b
    assert sum(w["bank"].values()) == 16384
    total = sum(
        counts[k]
        for k in ("train", "calibration", "test", "neural", "arena", "arena_v")
    )
    out = dict(
        counts=dict(counts),
        generic_receipts=total,
        x1=xx,
        search=s,
        quality=q,
        teacher_blocks=blocks,
        E_blocks=eb,
        V_blocks=vb,
        weight_before=before,
        weight_after=p["masses"],
        credits=len(p["events"]),
        blocks=sum(e["n"] for e in p["events"]),
        scope="independent serialized exact facts and OpenSpiel subset; NumPy checkpoint inference and loss replay; approximate gate not exact, same-seed B128 not independent posterior truth. Fixed arm order timing confound, descriptive E cost only. Candidate-specific proxy credit correlated across treatments; aliases and censored games excluded. Q selected alias not recredited.",
    )
    write(D / "AUDIT140.json", out)
    write(D / "MATHHARNESS140.json", w)
    print("AUDIT", total, counts, "X1", xx, flush=True)
    print("E", eb, "V", vb, "TRAIN_BLOCKS", blocks, flush=True)
    print("EXACT", q["search_exact"], q["neural_exact"], flush=True)
    print(
        "ARENA",
        q["arena"]["total"],
        q["arena"]["active"],
        "V",
        q["arena_v"]["total"],
        q["arena_v"]["active"],
        flush=True,
    )
    print("WEIGHTS", before, p["masses"], flush=True)


if __name__ == "__main__":
    main()
