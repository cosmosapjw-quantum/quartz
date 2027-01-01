from checkpoint149 import *
from metrics149 import load, check140, common, regret, group, sem, cpu, work
from model149 import rowcheck, empirical
from external149 import replay, pyspiel, minimax
import collections as C, statistics as st, math

P = read(D / "PLAN149.json")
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
    from functools import lru_cache

    xs = q["allocation141"]
    assert q["arm"] in ("A", "AH") and len(xs) <= 8
    forced = 0
    changes = 0
    last = None
    for j, x in enumerate(xs):
        h = x["horizon"]
        assert h == 8 - j and x["t"] == 12 + j and x["price"] == 0.01
        fee = 0.02 if q["arm"] == "AH" else 0.0
        assert x["last"] == last and x["switch_fee"] == fee
        rows = x["rows"]
        scores = []
        for i, (n, v, known, mu, prior) in enumerate(rows):
            assert abs(mu - (known if known is not None else n * v / (n + 2))) < 1e-12
            o = max([-1.0] + [r[3] for j, r in enumerate(rows) if j != i])
            w = n * v
            a = 1 + (n + w) / 2
            b = 1 + (n - w) / 2

            @lru_cache(None)
            def V(k, t, left):
                aa = a + k
                bb = b + t - k
                g = max((aa - bb) / (aa + bb), o)
                if not left:
                    return g
                return max(
                    g,
                    -0.01
                    + (aa * V(k + 1, t + 1, left - 1) + bb * V(k, t + 1, left - 1))
                    / (aa + bb),
                )

            scores.append(
                0.0 if known is not None else max(0.0, V(0, 0, h) - max(mu, o))
            )
        assert max(abs(a - b) for a, b in zip(scores, x["scores"])) < 1e-12
        adjusted = [
            max(0.0, s - (fee if last is not None and i != last else 0.0))
            for i, s in enumerate(scores)
        ]
        assert max(abs(a - b) for a, b in zip(adjusted, x["adjusted"])) < 1e-12
        best = max(adjusted)
        i = x["chosen"]
        assert (i is not None) == (best > 1e-12)
        if i is None:
            assert j == len(xs) - 1 and x["actual"] is None and x["debit"] == 0
        else:
            assert (
                adjusted[i] >= best - 1e-12
                and x["actual"] == i
                and x["debit"] in (0, 1)
            )
            if last is not None:
                changes += last != i
            last = i
            forced += 1
        counts[q["arm"] + "_feedback_checks"] += 1
    if xs:
        counts[q["arm"] + "_feedback_roots"] += 1
        counts[q["arm"] + "_forced_steps"] += forced
        counts[q["arm"] + "_feedback_switches"] += changes
        counts[q["arm"] + "_purchased_" + str(forced)] += 1
    return forced, changes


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
        encoding_cpu=q["encoding_cpu_ns"],
        encoding_wall=q["encoding_wall_ns"],
        capture_payload=q["capture_payload_bytes"],
        capture_owned=q["capture_owned_bytes"],
        encoded_bytes=q["encoded_bytes"],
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
    q = r["teachers143"]["DV"]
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


def capture(r):
    q = r["teachers143"]["DV"]
    ex = q["expansion145"]
    facts = {tuple(f["suffix"]): f for f in q["facts"]}
    c = C.Counter(
        captures=ex["captures"],
        capture_invalid=ex["invalid"],
        capture_exact_available=ex["exact_available"],
        capture_ordinary_available=ex["ordinary_available"],
        capture_zero_visits=ex["exact_without_visits"],
        capture_proof_nonterminal=ex["proof_nonterminal"],
    )
    assert ex["legacy_visited"] == len(q["interior144"]["rows"])
    assert ex["proof_nonterminal"] == sum(not z["terminal"] for z in q["facts"])
    seen = set()
    for pair in ex["pairs"]:
        c["capture_pairs"] += 1
        c["same_depth_pairs"] += pair["same_depth"]
        for tag, z in ((k, pair[k]) for k in ("exact", "ordinary")):
            h = tuple(z["suffix"])
            assert h not in seen
            seen.add(h)
            y = facts[h]["v"] if h in facts else None
            assert y == z["value_exact"]
            if y is not None:
                assert not facts[h]["terminal"]
            child = [
                -facts[h + (m,)]["v"] if h + (m,) in facts else None
                for m in z["legal_debug"]
            ]
            assert child == z["child_exact"]
            raw = dict(z["raw_policy"])
            p = [raw[m] / sum(raw.values()) for m in z["legal_debug"]]
            assert max(abs(a - b) for a, b in zip(p, z["empirical"])) < 1e-6
            if tag == "exact":
                assert y in (-1, 0, 1) and all(v is None or v <= y for v in child)
                if y < 1:
                    assert all(v is not None for v in child)
                support = [v == y for v in child]
                assert any(support) and support == z["support"]
                mass = sum(v for v, t in zip(p, support) if t)
                opt = [
                    (v / mass if mass else 1 / sum(support)) if t else 0.0
                    for v, t in zip(p, support)
                ]
                assert max(abs(a - b) for a, b in zip(opt, z["policy_exact"])) < 1e-6
                c.update(
                    capture_selected_zero_visits=z["child_visits"] == 0,
                    capture_value_changed=abs(y - z["value_empirical"]) > 1e-6,
                    capture_policy_changed=max(abs(a - b) for a, b in zip(p, opt))
                    > 1e-6,
                )
                c["capture_class_" + str(y)] += 1
            else:
                assert y is None and z["policy_exact"] is None
            counts["expansion_target_checks"] += 1
            l = r["lane"]
            if l in GAMES:
                assert list(map(int, h)) == z["suffix_ids"]
                hh = r["history"] + z["suffix_ids"]
                state = replay(GAMES[l], hh)
                assert (
                    not state.is_terminal()
                    and list(state.legal_actions()) == z["legal"]
                    and state.current_player() == (0 if z["player"] == 1 else 1)
                )
                x = independent_features(l, hh)
                assert max(abs(a - b) for a, b in zip(x, z["x"])) < 1e-6
                counts["expansion_feature_checks"] += 1
                if y is not None and (
                    l == "tictactoe"
                    or (l == "hex5" and len(state.legal_actions()) <= 6)
                ):
                    v = minimax(state)
                    assert max(v) == y and all(
                        v0 == max(v) for v0, t in zip(v, z["support"]) if t
                    )
                    counts["expansion_minimax_checks"] += 1
    return c


def spread(d):
    return max(
        max(v[k] for v in d.values()) - min(v[k] for v in d.values()) for k in (0, 1)
    )


def scan():
    data = {}
    out = {}
    gate = read(D / "STOP149.json")
    assert all(z["choice"] is None for z in gate["native"].values())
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
            ad = C.defaultdict(list)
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
                c.update(capture(r))
                for a in ("OS", "OX", "LX", "TL", "CA", "DV", "M0"):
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
                assert (
                    ts["LX"]["facts"] == ts["OS"]["facts"] == ts["OX"]["facts"]
                    and ts["LX"]["bounds"] == ts["OS"]["bounds"] == ts["OX"]["bounds"]
                    and ts["LX"]["expansion145"] == ts["OX"]["expansion145"]
                    and ts["LX"]["interior144"] == ts["OX"]["interior144"]
                )
                assert (
                    ts["TL"]["facts"] == ts["LX"]["facts"]
                    and ts["TL"]["expansion145"] == ts["LX"]["expansion145"]
                    and ts["TL"]["interior144"] == ts["LX"]["interior144"]
                )
                assert (
                    ts["CA"]["facts"] == ts["TL"]["facts"]
                    and ts["CA"]["expansion145"] == ts["TL"]["expansion145"]
                    and ts["CA"]["interior144"] == ts["TL"]["interior144"]
                )
                assert (
                    ts["DV"]["facts"] == ts["CA"]["facts"]
                    and ts["DV"]["expansion145"] == ts["CA"]["expansion145"]
                    and ts["DV"]["interior144"] == ts["CA"]["interior144"]
                )
                c["stream_fact_parity"] += 1
                c["OX_export_wall"] += ts["OX"]["export_wall_ns"]
                c["OX_export_cpu"] += ts["OX"]["export_cpu_ns"]
                c["LX_export_wall"] += ts["LX"]["export_wall_ns"]
                c["LX_export_cpu"] += ts["LX"]["export_cpu_ns"]
                c["TL_export_cpu"] += ts["TL"]["export_cpu_ns"]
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
                    g = gate["native"][l]["choice"]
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
                if sp not in ("calibration", "test"):
                    continue
                for name, x in r["extra"].items():
                    if name == "V":
                        continue
                    receipt(x, l, h)
                    check_extra(x)
                    counts[sp] += 1
                    tot[name].update(cost(x))
                for arm, control in (("A", "C"), ("AH", "CH")):
                    a = r["extra"][arm]
                    k = r["extra"][control]
                    forced, changes = kg_check(a)
                    c[arm + "_forced"] += forced
                    c[arm + "_switches"] += changes
                    assert k["target142"] == a["evals"] and k["evals"] <= a["evals"]
                    matched = k["evals"] == a["evals"]
                    c[arm + "_matched"] += matched
                    c[arm + "_changed_B"] += a["best_debug"] != b["best_debug"]
                    if matched:
                        c[arm + "_changed_C"] += a["best_debug"] != k["best_debug"]
                        dd = dif(d, k["best_index"], a["best_index"])
                        ad[arm].append(st.mean(dd))
                        c[arm + "_informative"] += rg > 0.1
                        c[arm + "_violations"] += max(dd) > 0.1 + 1e-9
                if sp != "test":
                    continue
                ac = r["extra"]["AC"]
                cc = r["extra"]["CC"]
                sel = read(D / "ALLOC149.json")["lanes"][l][
                    "small" if len(r["legal"]) <= 32 else "large"
                ]["choice"]
                assert ac["arm"] == sel
                if sel == "B":
                    assert same(b, ac) and same(b, cc)
                else:
                    assert same(r["extra"][sel], ac)
                    assert same(r["extra"]["C" if sel == "A" else "CH"], cc)
                assert ac["evals"] == cc["evals"]
                c["AC_matched"] += 1
                c["AC_active"] += sel != "B"
                c["AC_changed"] += ac["best_debug"] != cc["best_debug"]
                c["AC_violations"] += (
                    max(dif(d, cc["best_index"], ac["best_index"])) > 0.1 + 1e-9
                )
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
                    assert set(ar) == {"OS", "CA", "BV", "DV"}
                    for arm, q in ar.items():
                        receipt(q, l, h)
                        check_extra(q)
                        counts[sp] += 1
                        counts["paired_timing_receipts"] += 1
                        assert same(ts["CA" if arm == "BV" else arm], q)
                        assert empirical(q) == empirical(b)
                        c[arm + "_timing_cpu"] += cost(q)["cpu"]
                        c[arm + "_timing_wall"] += cost(q)["wall"]
                    assert (
                        ar["CA"]["expansion145"]
                        == ar["BV"]["expansion145"]
                        == ar["DV"]["expansion145"]
                        and ar["CA"]["interior144"]
                        == ar["BV"]["interior144"]
                        == ar["DV"]["interior144"]
                    )
                    for x, y in (
                        ("CA", "OS"),
                        ("BV", "CA"),
                        ("DV", "BV"),
                        ("DV", "CA"),
                    ):
                        q = ar[x]
                        v = ar[y]
                        q0 = cost(q)
                        v0 = cost(v)
                        logs[x + "vs" + y].append(
                            0.5
                            * (
                                math.log(
                                    (
                                        q0["wall"]
                                        + q0["export_wall"]
                                        + q0["encoding_wall"]
                                    )
                                    / (
                                        v0["wall"]
                                        + v0["export_wall"]
                                        + v0["encoding_wall"]
                                    )
                                )
                                + math.log(
                                    max(
                                        1,
                                        q0["cpu"]
                                        + q0["export_cpu"]
                                        + q0["encoding_cpu"],
                                    )
                                    / max(
                                        1,
                                        v0["cpu"]
                                        + v0["export_cpu"]
                                        + v0["encoding_cpu"],
                                    )
                                )
                            )
                        )
                    for arm, q in ar.items():
                        c[arm + "_timing_export_cpu"] += q["export_cpu_ns"]
                        c[arm + "_timing_encode_cpu"] += q["encoding_cpu_ns"]
                        c[arm + "_timing_export_wall"] += q["export_wall_ns"]
                        c[arm + "_timing_encode_wall"] += q["encoding_wall_ns"]
                    c["timing_pairs"] += 1
            summary[l] = dict(
                c,
                totals={k: dict(v) for k, v in tot.items()},
                log_cost={k: st.mean(v) for k, v in logs.items()},
                V_degrade=st.mean(vd) if vd else None,
                V_worst=max(worst) if worst else None,
                allocation_degrade={k: st.mean(v) for k, v in ad.items()},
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
        for r in rows:
            for a, q in r["teachers143"].items():
                if a != "DV":
                    q.pop("expansion145", None)
                    q.pop("interior144", None)
        print(
            "AUDIT_PANEL",
            sp,
            sum(x["roots"] for x in summary.values()),
            "aux",
            sum(x.get("aux_rows", 0) for x in summary.values()),
            flush=True,
        )
    from fit149 import fit

    fit0 = read(D / "ALLOC149.json")
    assert (
        fit0["source"] == sha(D / "RUN_CALIBRATION149.json")
        and fit([r for rs in data["calibration"].values() for r in rs]) == fit0["lanes"]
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
