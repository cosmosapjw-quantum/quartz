from checkpoint144 import *
from metrics144 import load, check140, common, regret, group, sem, cpu, work
from model144 import rowcheck, empirical
from external144 import replay, pyspiel, minimax
import collections as C, statistics as st, math

P = read(D / "PLAN144.json")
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


def load_pass(sp, n):
    rows, m = load(sp)
    assert len(m["results"]) == n and all(x["status"] == "PASS" for x in m["results"])
    return rows, m


def by_lane(rows):
    out = C.defaultdict(list)
    for r in rows:
        out[r["lane"]].append(r)
    return out


def mean_group(d):
    out = C.defaultdict(list)
    for l, v in d.items():
        out[group(l)].append(v)
    return {k: st.mean(v) for k, v in sorted(out.items())}


def pref(q):
    return [
        {k: v for k, v in x.items() if k not in ("thread_cpu_ns", "wall_ns")}
        for x in q["meta140"]
    ]


def same(a, b):
    return (
        sem(a) == sem(b)
        and pref(a) == pref(b)
        and a["q_est"] == b["q_est"]
        and a["allocation141"] == b["allocation141"]
    )


def redistribute(p, bs, inclusive):
    ell = max(l for l, u in bs)
    T = [i for i, (l, u) in enumerate(bs) if l == ell]
    cert = ell >= max(u for l, u in bs)
    D0 = [
        i
        for i, (l, u) in enumerate(bs)
        if u < ell or inclusive and cert and l < ell and u <= ell
    ]
    q = p.copy()
    mass = sum(p[i] for i in D0)
    z = sum(p[i] for i in T)
    if mass:
        for i in D0:
            q[i] = 0.0
        for i in T:
            q[i] += mass * (p[i] / z if z else 1 / len(T))
    return q


def check_extra(q):
    p = q["empirical"]
    bs = q["bounds"]
    for a, k in ((False, "strict143"), (True, "inclusive143")):
        z = redistribute(p, bs, a)
        assert max(abs(x - y) for x, y in zip(z, q[k])) < 1e-6
        assert (
            sum((y - x) * (l if y >= x else u) for x, y, (l, u) in zip(p, z, bs))
            >= -2e-6
        )
        counts["teacher_receipt_targets"] += 1
    assert (
        abs(
            q["project143"]
            - min(
                max(u for l, u in bs), max(max(l for l, u in bs), q["empirical_value"])
            )
        )
        < 1e-7
    )
    top = max(u for l, u in bs)
    n_top = sum(u == top for l, u in bs)
    second = max([-1] + [u for l, u in bs if u < top])
    w = next(
        (
            i
            for i, (l, u) in enumerate(bs)
            if l >= (second if u == top and n_top == 1 else top)
        ),
        None,
    )
    assert q["teacher_witness143"] == (q["legal"][w] if w is not None else None)
    assert q["audit_wall_ns"] >= 0 and q["audit_cpu_ns"] >= 0
    for pr in q["meta140"]:
        x = pr["risk143"]
        if not x:
            continue
        rows = x["rows"]
        i = x["chosen"]
        assert rows[i][0] == pr["best_debug"] and len(rows) == len(q["legal_debug"])
        assert {r[0] for r in rows} == set(q["legal_debug"])
        for m, n, v, l, u, p0 in rows:
            mu = n * v / (n + 2)
            r = math.sqrt(max(0.0, (1 - mu * mu) / (n + 3)))
            ll, uu = (-1.0, 1.0) if not n else (max(-1.0, mu - r), min(1.0, mu + r))
            assert abs(ll - l) < 1e-12 and abs(uu - u) < 1e-12
        risk = max(
            0.0, max([-1.0] + [r[4] for j, r in enumerate(rows) if j != i]) - rows[i][3]
        )
        rem = max(1.0, (q["cap"] - pr["at"]) * pr["evals"] / (pr["at"] + 1))
        assert (
            abs(risk - x["risk"]) < 1e-12
            and abs(rem - x["estimated_remaining_calls"]) < 1e-12
            and abs(risk / rem - x["price"]) < 1e-12
        )
        assert (
            sum(r[1] == 0 for r in rows) == x["unvisited"]
            and abs(sum(r[5] for r in rows if r[1] == 0) - x["unvisited_prior"]) < 1e-10
        )
        counts["risk_prefix_checks"] += 1


def kg_check(q):
    for x in q["allocation141"]:
        assert q["arm"] == "A"
        m = x["m"]
        steps = x["steps"]
        rows = x["rows"]
        assert (
            m in (0, 1, 2, 4, 8)
            and len(steps) == m
            and [z["t"] for z in steps] == list(range(12, 12 + m))
        )
        scores = []
        for i, (n, v, known, mu, prior) in enumerate(rows):
            assert abs(mu - (known if known is not None else n * v / (n + 2))) < 1e-12
            o = max([-1.0] + [r[3] for j, r in enumerate(rows) if j != i])
            w = n * v
            a = 1 + (n + w) / 2
            b = 1 + (n - w) / 2
            rise = lambda u, k: math.prod(u + j for j in range(k))

            def g(m):
                return (
                    0.0
                    if known is not None
                    else max(
                        0.0,
                        sum(
                            math.comb(m, k)
                            * rise(a, k)
                            * rise(b, m - k)
                            / rise(a + b, m)
                            * max((w + 2 * k - m) / (a + b + m), o)
                            for k in range(m + 1)
                        )
                        - max(mu, o),
                    )
                    - 0.005 * m
                )

            scores.append([g(k) for k in (1, 2, 4, 8)])
        assert (
            max(
                [0.0]
                + [
                    abs(u - v)
                    for a, b in zip(scores, x["scores"])
                    for u, v in zip(a, b)
                ]
            )
            < 1e-12
        )
        best = max([0.0] + [s for row in scores for s in row])
        i = x["chosen"]
        assert (i is not None) == (best > 1e-12)
        if i is not None:
            assert scores[i][[1, 2, 4, 8].index(m)] >= best - 1e-12 and all(
                z["actual"] == i and z["debit"] in (0, 1) for z in steps
            )
        counts["kg_blocks"] += 1
        counts["forced_steps"] += m
        counts["block_" + str(m)] += 1


def labels(r, sp):
    l = r["lane"]
    h = r["history"]
    d = {}
    for z in r["decision143"]:
        i = z["index"]
        assert i not in d and 0 <= i < len(r["legal"])
        h1 = h + [r["legal"][i]]
        vs = z["values"]
        assert len(vs) == 2 and all(-1.000001 <= a <= 1.000001 for a in vs)
        if z["terminal"]:
            assert vs[0] == vs[1] in (-1, 0, 1) and not z["receipts"]
            if l in GAMES:
                s = replay(GAMES[l], h1)
                assert s.is_terminal() and vs[0] == s.returns()[len(h) % 2]
        else:
            assert len(z["receipts"]) == 2
            for q, v in zip(z["receipts"], vs):
                assert (
                    q["arm"] == "B"
                    and q["cap"] == 64
                    and abs(v + q["empirical_value"]) < 1e-12
                )
                receipt(q, l, h1)
                check_extra(q)
                counts[sp] += 1
                counts["reference_child_receipts"] += 1
        d[i] = vs
        counts["contender_labels"] += 1
        counts["same_batch_value"] += abs(vs[0] - vs[1]) < 1e-12
        counts["terminal_labels"] += z["terminal"]
    return d


def dif(d, i, j):
    return [a - b for a, b in zip(d[i], d[j])]


def expected(r, g):
    if not g:
        return None
    return next(
        (
            z
            for z in r["B"]["meta140"]
            if z["at"] == g["slot"]
            and z["risk143"] is not None
            and z["risk143"]["price"] <= g["price"]
            and z["risk143"]["risk"] <= g["eps"]
        ),
        None,
    )


def compare_v(r, g, d):
    b = r["B"]
    v = r["extra"]["V"]
    z = expected(r, g)
    assert v["stop_gate143"] == ([g["slot"], g["price"], g["eps"]] if g else None)
    assert (v["stop"] == "risk_halt") == bool(z)
    if z:
        assert (
            v["best_debug"] == z["best_debug"]
            and v["evals"] == z["evals"]
            and v["visits"] == z["at"]
        )
        assert pref(v) == [x for x in pref(b) if x["at"] <= z["at"]]
    else:
        assert same(b, v)
    counts["runtime_prefix_checks"] += 1
    return z, dif(d, b["best_index"], v["best_index"])


def cost(q):
    return dict(
        evals=q["evals"],
        visits=q["visits"],
        facts=q["new_facts"],
        observed=q["observed"]["nodes"],
        paid=q["paid"]["nodes"],
        edge_reads=q["observed"]["edge_reads"],
        cpu=cpu(q) + q["audit_cpu_ns"],
        wall=q["wall_ns"] + q["audit_wall_ns"],
        audit_cpu=q["audit_cpu_ns"],
        audit_wall=q["audit_wall_ns"],
        export_cpu=q["export_cpu_ns"],
        export_wall=q["export_wall_ns"],
    )


def independent_features(l, h):
    if l == "tictactoe":
        b = [0] * 9
        cp = 1 if len(h) % 2 == 0 else -1
        for i, a in enumerate(h):
            assert b[a] == 0
            b[a] = 1 if i % 2 == 0 else -1
        x = [0.0] * 153
        for t in range(min(7, len(h)) + 1):
            if t:
                b[h[-t]] = 0
            for i, v in enumerate(b):
                if v == cp:
                    x[18 * t + i] = 1.0
                elif v == -cp:
                    x[18 * t + 9 + i] = 1.0
        if cp == 1:
            x[-9:] = [1.0] * 9
    elif l == "hex5":
        b = [0] * 25
        cp = 1 if len(h) % 2 == 0 else -1
        for i, a in enumerate(h):
            assert b[a] == 0
            b[a] = 1 if i % 2 == 0 else -1
        x = [float(v == cp) for v in b] + [float(v == -cp) for v in b]
    elif l == "gravity_connect4":
        b = [0] * 42
        he = [0] * 7
        cp = 1 if len(h) % 2 == 0 else -1
        for i, a in enumerate(h):
            b[7 * he[a] + a] = 1 if i % 2 == 0 else -1
            he[a] += 1
        x = [float(v == cp) for v in b] + [float(v == -cp) for v in b]
    else:
        return None
    y = [0.0] * 256
    mask = (1 << 64) - 1
    for i, v in enumerate(x):
        if not v:
            continue
        k = (i + 0x9E3779B97F4A7C15) & mask
        k = ((k ^ (k >> 30)) * 0xBF58476D1CE4E5B9) & mask
        k = ((k ^ (k >> 27)) * 0x94D049BB133111EB) & mask
        k ^= k >> 31
        y[k % 256] += v if k >> 63 == 0 else -v
    return y


def interior(r):
    q = r["teachers143"]["OX"]
    ex = q["interior144"]
    facts = {tuple(f["suffix"]): f for f in q["facts"]}
    assert len(ex["rows"]) <= 4
    seen = set()
    c = C.Counter()
    for z in ex["rows"]:
        h = tuple(z["suffix"])
        assert h not in seen
        seen.add(h)
        f = facts[h]
        assert not f["terminal"] and f["v"] == z["value_exact"]
        child = [
            -facts[h + (m,)]["v"] if h + (m,) in facts else None
            for m in z["legal_debug"]
        ]
        assert child == z["child_exact"] and all(
            v is None or v <= f["v"] for v in child
        )
        if f["v"] < 1:
            assert all(v is not None for v in child)
        support = [v == f["v"] for v in child]
        assert any(support) and support == z["support"]
        p = z["empirical"]
        mass = sum(v for v, t in zip(p, support) if t)
        opt = [
            (v / mass if mass else 1 / sum(support)) if t else 0.0
            for v, t in zip(p, support)
        ]
        assert max(abs(a - b) for a, b in zip(opt, z["policy_exact"])) < 1e-6
        c.update(
            aux_rows=1,
            aux_value_changed=abs(z["value_exact"] - z["value_empirical"]) > 1e-6,
            aux_policy_changed=max(abs(a - b) for a, b in zip(p, opt)) > 1e-6,
            aux_exact_wins=z["value_exact"] == 1,
            aux_exact_draws=z["value_exact"] == 0,
            aux_exact_losses=z["value_exact"] == -1,
        )
        counts["interior_target_checks"] += 1
        l = r["lane"]
        if l in GAMES:
            assert list(map(int, h)) == z["suffix_ids"]
            hh = r["history"] + z["suffix_ids"]
            s = replay(GAMES[l], hh)
            assert (
                not s.is_terminal()
                and list(s.legal_actions()) == z["legal"]
                and s.current_player() == (0 if z["player"] == 1 else 1)
            )
            x = independent_features(l, hh)
            assert max(abs(a - b) for a, b in zip(x, z["x"])) < 1e-6, (l, hh, x, z["x"])
            counts["independent_interior_feature_checks"] += 1
            if l == "tictactoe" or (l == "hex5" and len(s.legal_actions()) <= 6):
                v = minimax(s)
                assert max(v) == z["value_exact"] and all(
                    v0 == max(v) for v0, t in zip(v, support) if t
                )
                counts["independent_interior_minimax"] += 1
    c.update(
        aux_examined=ex["examined"],
        aux_missing_node=ex["missing_node"],
        aux_missing_visits=ex["missing_visits"],
        aux_mismatched_legal=ex["mismatched_legal"],
    )
    return c


def spread(d):
    return max(
        max(v[k] for v in d.values()) - min(v[k] for v in d.values()) for k in (0, 1)
    )


def check_policy(rs, t, p, e):
    n = sv = bad = inf = 0
    ds = []
    worst = 0.0
    for r in rs:
        b = r["B"]
        d = {z["index"]: z["values"] for z in r["decision143"]}
        z = expected(r, dict(slot=t, price=p, eps=e))
        i = b["best_index"]
        j = r["legal_debug"].index(z["best_debug"]) if z else i
        dd = dif(d, i, j)
        ds.append(st.mean(dd))
        worst = max(worst, max(dd))
        if z:
            n += 1
            sv += b["evals"] - z["evals"]
            bad += max(dd) > 0.1 + 1e-9
            inf += spread(d) > 0.1
    return dict(
        slot=t,
        price=p,
        eps=e,
        stops=n,
        saved=sv,
        informative=inf,
        mean_degrade=st.mean(ds),
        worst=worst,
        violations=bad,
        eligible=inf >= 4 and sv > 0 and bad == 0 and st.mean(ds) <= 0.02 + 1e-9,
    )


def scan():
    data = {}
    out = {}
    fit = read(D / "FIT144.json")
    gate = read(D / "STOP144.json")
    assert (
        gate["fit_sha"] == sha(D / "FIT144.json")
        and gate["source"] == sha(D / "RUN_ACCEPTANCE144.json")
        and fit["source"] == sha(D / "RUN_CALIBRATION144.json")
    )
    for sp, n in (("train", 64), ("calibration", 24), ("acceptance", 24), ("test", 24)):
        rows, man = load_pass(sp, 23)
        assert len(rows) == 23 * n
        data[sp] = by_lane(rows)
        summary = {}
        for l, rs in data[sp].items():
            assert sorted(r["family"] for r in rs) == P[sp + "_seeds"]
            c = C.Counter()
            tot = C.defaultdict(C.Counter)
            logs = C.defaultdict(list)
            vd = []
            worst = []
            ad = []
            fd = C.defaultdict(list)
            reference_range = []
            for r in rs:
                rowcheck(r)
                b = r["B"]
                ts = r["teachers143"]
                h = r["history"]
                common(list(ts.values()))
                for a, q in ts.items():
                    receipt(q, l, h)
                    check_extra(q)
                    counts[sp] += 1
                    tot[a].update(cost(q))
                c["roots"] += 1
                c.update(interior(r))
                for a in ("S", "OX", "M0"):
                    q = ts[a]
                    c[a + "_parity"] += empirical(q) == empirical(b)
                    c[a + "_root_exact_new"] += sum(
                        x != y and x[0] == x[1]
                        for x, y in zip(q["bounds"], b["bounds"])
                    )
                    c[a + "_teacher_cert"] += (
                        q["teacher_witness143"] is not None
                        and b["teacher_witness143"] is None
                    )
                c["O_S_bound_match"] += ts["S"]["bounds"] == ts["OX"]["bounds"]
                c["OX_export_wall"] += ts["OX"]["export_wall_ns"]
                c["OX_export_cpu"] += ts["OX"]["export_cpu_ns"]
                for z in r["trajectory142"]:
                    q = z["receipt"]
                    receipt(q, l, z["history"])
                    check_extra(q)
                    counts[sp] += 1
                    counts["trajectory_receipts"] += 1
                if sp == "train":
                    assert not r["pairs143"] and not r["decision143"]
                    continue
                ref = r["reference"]
                receipt(ref, l, h)
                check_extra(ref)
                counts[sp] += 1
                d = labels(r, sp)
                assert b["best_index"] in d and ref["best_index"] in d
                for pr in b["meta140"]:
                    if pr["risk143"]:
                        assert r["legal_debug"].index(pr["best_debug"]) in d
                rg = spread(d)
                reference_range.append(rg)
                c["reference_flat"] += rg <= 1e-12
                c["reference_informative"] += rg > 0.1
                if sp in ("acceptance", "test"):
                    g = (fit if sp == "acceptance" else gate)["native"][l]["choice"]
                    v = r["extra"]["V"]
                    receipt(v, l, h)
                    check_extra(v)
                    counts[sp] += 1
                    z, dd = compare_v(r, g, d)
                    vd.append(st.mean(dd))
                    worst.append(max(dd))
                    c["V_stops"] += bool(z)
                    c["V_saved"] += b["evals"] - v["evals"]
                    c["V_violations"] += max(dd) > 0.1 + 1e-9
                    c["V_informative_stops"] += bool(z) and rg > 0.1
                    c["V_changed_best"] += v["best_debug"] != b["best_debug"]
                    tot["V"].update(cost(v))
                if sp != "test":
                    continue
                a = r["extra"]["A"]
                k = r["extra"]["C"]
                for name, x in r["extra"].items():
                    if name == "V":
                        continue
                    receipt(x, l, h)
                    check_extra(x)
                    counts[sp] += 1
                    tot[name].update(cost(x))
                kg_check(a)
                assert k["target142"] == a["evals"] and k["evals"] <= a["evals"]
                matched = k["evals"] == a["evals"]
                c["A_C_matched"] += matched
                c["A_changed_best_B"] += a["best_debug"] != b["best_debug"]
                if matched:
                    c["A_changed_best_C"] += a["best_debug"] != k["best_debug"]
                    ad.append(st.mean(dif(d, k["best_index"], a["best_index"])))
                    c["A_C_informative"] += rg > 0.1
                for arm in ("F12", "F32"):
                    x = r["extra"][arm]
                    delta = dif(d, b["best_index"], x["best_index"])
                    fd[arm].append(st.mean(delta))
                    c[arm + "_violations"] += max(delta) > 0.1 + 1e-9
                    c[arm + "_saved"] += b["evals"] - x["evals"]
                pairs = r["pairs143"]
                assert len(pairs) == 2 and pairs[0]["order"] == pairs[1]["order"][::-1]
                for pair in pairs:
                    ar = pair["arms"]
                    assert set(ar) == {"B", "S", "M0", "O"}
                    for arm, q in ar.items():
                        receipt(q, l, h)
                        check_extra(q)
                        counts[sp] += 1
                        counts["paired_timing_receipts"] += 1
                        assert same(ts["OX" if arm == "O" else arm], q)
                        assert empirical(q) == empirical(b)
                        c[arm + "_timing_cpu"] += cost(q)["cpu"]
                        c[arm + "_timing_wall"] += cost(q)["wall"]
                    for x, y in (("M0", "B"), ("O", "M0"), ("S", "B"), ("O", "S")):
                        q = ar[x]
                        v = ar[y]
                        logs[x + "vs" + y].append(
                            0.5
                            * (
                                math.log(cost(q)["wall"] / cost(v)["wall"])
                                + math.log(
                                    max(1, cost(q)["cpu"]) / max(1, cost(v)["cpu"])
                                )
                            )
                        )
                    c["timing_pairs"] += 1
            summary[l] = dict(
                c,
                totals={k: dict(v) for k, v in tot.items()},
                log_cost={k: st.mean(v) for k, v in logs.items()},
                V_degrade=st.mean(vd) if vd else None,
                V_worst=max(worst) if worst else None,
                A_C_degrade=st.mean(ad) if ad else None,
                fixed_degrade={k: st.mean(v) for k, v in fd.items()},
                reference_range=st.mean(reference_range) if reference_range else None,
            )
        out[sp] = summary
        # Retain only fields needed by independent model/selection replay.
        for r in rows:
            r["pairs143"] = []
            r["trajectory142"] = []
            for z in r["decision143"]:
                z.pop("receipts", None)
            for q in [r["B"], *r["teachers143"].values(), *r["extra"].values()] + (
                [r["reference"]] if r["reference"] else []
            ):
                for pr in q["meta140"]:
                    if pr["risk143"]:
                        pr["risk143"] = {k: pr["risk143"][k] for k in ("price", "risk")}
                for k in ("facts", "allocation141", "prefix"):
                    q.pop(k, None)
        print(
            "AUDIT_PANEL",
            sp,
            sum(x["roots"] for x in summary.values()),
            "aux",
            sum(x.get("aux_rows", 0) for x in summary.values()),
            flush=True,
        )
    for l, rs in data["calibration"].items():
        opts = [
            check_policy(rs, t, p, e)
            for t in P["risk_slots"]
            for p in P["risk_prices"]
            for e in P["risk_eps"]
        ]
        good = [z for z in opts if z["eligible"]]
        ch = (
            max(good, key=lambda z: (z["saved"], -z["eps"], -z["price"], -z["slot"]))
            if good
            else None
        )
        assert (
            opts == fit["native"][l]["candidates"] and ch == fit["native"][l]["choice"]
        )
    for l, rs in data["acceptance"].items():
        ch = fit["native"][l]["choice"]
        z = check_policy(rs, ch["slot"], ch["price"], ch["eps"]) if ch else None
        assert (
            z == gate["native"][l]["acceptance"]
            and (z if z and z["eligible"] else None) == gate["native"][l]["choice"]
        )
    return data, out


def additional():
    nr, _ = load_pass("neural", 46)
    games = {}
    for r in nr:
        for nn in r["arms"].values():
            q = nn["search"]
            assert (
                len(nn["prior"]) == len(q["legal"]) and abs(sum(nn["prior"]) - 1) < 1e-5
            )
            receipt(q, r["lane"], r["history"])
            check_extra(q)
            counts["neural"] += 1
    for sp, n in (("arena", 46), ("arena_native", 23)):
        rs, man = load_pass(sp, n)
        games[sp] = rs
        for g in rs:
            st0 = g["initial_plies"]
            assert g["terminal"] == (g["candidate_wdl"] is not None) and len(
                g["history"]
            ) == st0 + len(g["moves"])
            for i, z in enumerate(g["moves"]):
                q = z["receipt"]
                h = g["history"][: st0 + i]
                assert q["best"] == g["history"][st0 + i]
                assert z["network"] == (
                    "Q" if z["player"] == g["candidate_player"] else "B"
                )
                assert q["arm"] == (
                    "V" if sp == "arena_native" and z["network"] == "Q" else "B"
                )
                assert z["player"] == (1 if len(h) % 2 == 0 else -1)
                receipt(q, g["lane"], h)
                check_extra(q)
                counts[sp] += 1
    return nr, games
