from checkpoint142 import *
from metrics142 import load, check140, common, regret, group, sem, cpu, work
from model142 import rowcheck
from external142 import replay, pyspiel
import collections as C, statistics as st, math

P = read(D / "PLAN142.json")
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


def labels(r, sp):
    l = r["lane"]
    h = r["history"]
    d = {}
    for z in r["decision141"]:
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
                counts[sp] += 1
                counts["reference_child_receipts"] += 1
        d[i] = vs
        counts["contender_labels"] += 1
        counts["same_batch_value"] += abs(vs[0] - vs[1]) < 1e-12
        counts["terminal_labels"] += z["terminal"]
    assert (
        r["B"]["best_index"] in d
        and r["extra"]["A"]["best_index"] in d
        and r["reference"]["best_index"] in d
    )
    for p in r["B"]["meta140"]:
        if p["at"] in (12, 32):
            assert r["legal_debug"].index(p["best_debug"]) in d
    return d


def loss(d, i):
    return st.mean(max(v[k] for v in d.values()) - d[i][k] for k in (0, 1))


def diff(d, i, j):
    return [a - b for a, b in zip(d[i], d[j])]


def expected(r, gate):
    if not gate:
        return None
    return next(
        (
            x
            for x in r["B"]["meta140"]
            if x["at"] == gate["slot"] and x["share"] >= gate["share"]
        ),
        None,
    )


def match_v(r, v, gate):
    b = r["B"]
    z = expected(r, gate)
    assert (v["stop"] == "approximate_halt") == bool(z)
    assert v["stop_gate140"] == ([gate["slot"], gate["share"]] if gate else None)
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


def totals(q):
    return dict(
        evals=q["evals"],
        visits=q["visits"],
        cert=int(q["certificate"]),
        cpu=cpu(q),
        thread=q["thread_cpu_ns"],
        child=q["child_cpu_ns"],
        wall=q["wall_ns"],
        nodes=work(q),
        paid=q["paid"]["nodes"],
    )


def kg_check(q):
    for x in q["allocation141"]:
        assert q["arm"] == "A" and [v["t"] for v in x["steps"]] == [12, 13, 14, 15]
        rows = x["rows"]
        sc = []
        for i, (n, mu, known, m, prior) in enumerate(rows):
            assert n >= 0 and -1.000001 <= mu <= 1.000001 and prior >= 0
            assert abs(m - (known if known is not None else n * mu / (n + 2))) < 1e-12
            o = max([-1.0] + [v[3] for j, v in enumerate(rows) if j != i])
            if known is not None:
                g = 0.0
            else:
                w = n * mu
                a = 1 + (n + w) / 2
                b = 1 + (n - w) / 2
                rise = lambda u, k: math.prod(u + j for j in range(k))
                g = max(
                    0.0,
                    (
                        sum(
                            math.comb(4, k)
                            * rise(a, k)
                            * rise(b, 4 - k)
                            / rise(a + b, 4)
                            * max((w + 2 * k - 4) / (a + b + 4), o)
                            for k in range(5)
                        )
                        - max(m, o)
                    )
                    / 4,
                )
            sc.append(g)
        assert max([0.0] + [abs(a - b) for a, b in zip(sc, x["scores"])]) < 1e-12
        c = x["chosen"]
        assert (c is not None) == (max(sc, default=0) > 1e-12)
        if c is not None:
            assert sc[c] >= max(sc) - 1e-12 and all(
                z["actual"] == c for z in x["steps"]
            )
        assert all(
            0 <= z["actual"] < len(rows) and z["debit"] in (0, 1) for z in x["steps"]
        )
        counts["kg_blocks"] += 1
        counts["forced_blocks"] += c is not None
        counts["forced_steps"] += 4 * int(c is not None)


def audit_search():
    data = {}
    out = {}
    gate = read(D / "STOP142.json")["native"]
    for sp, n in (("train", 64), ("calibration", 24), ("test", 24)):
        rows, man = load_pass(sp, 23)
        assert len(rows) == 23 * n
        data[sp] = by_lane(rows)
        summary = {}
        for l, rs in data[sp].items():
            assert sorted(r["family"] for r in rs) == P[sp + "_seeds"]
            c = C.Counter()
            tot = C.defaultdict(C.Counter)
            loghn = []
            loghe = []
            logvb = []
            ad = []
            vd = []
            worst = []
            maxn = maxh = 0
            for r in rs:
                rowcheck(r)
                b, j, k = r["B"], r["J"], r["K"]
                h = r["history"]
                alias = r["teacher_alias142"]
                qs = [b] + ([] if alias else [j, k])
                common(qs)
                for q in qs:
                    receipt(q, l, h)
                    counts[sp] += 1
                c.update(
                    roots=1,
                    matched=r["matched142"],
                    aliases=alias,
                    trajectory_roots=bool(r["trajectory142"]),
                    B=b["evals"],
                    J=0 if alias else j["evals"],
                    K=k["evals"],
                )
                if r["matched142"]:
                    assert k["evals"] == r["teacher_debit142"]
                else:
                    assert (
                        k["evals"] < r["teacher_debit142"]
                        and k["stop"] == "call_budget_visit_cap"
                    )
                last = None
                for z in r["trajectory142"]:
                    if last is not None:
                        assert z["history"] == last
                    q = z["receipt"]
                    receipt(q, l, z["history"])
                    counts[sp] += 1
                    counts["trajectory_receipts"] += 1
                    last = z["history"] + ([q["best"]] if z["applied"] else [])
                    c["trajectory_calls"] += q["evals"]
                if last is not None:
                    assert last == h
                if sp == "train":
                    assert not r["pairs141"] and not r["decision141"]
                    continue
                ref = r["reference"]
                a = r["extra"]["A"]
                receipt(ref, l, h)
                receipt(a, l, h)
                counts[sp] += 2
                kg_check(a)
                d = labels(r, sp)
                ad.append(st.mean(diff(d, b["best_index"], a["best_index"])))
                c["A_changed_best"] += b["best_debug"] != a["best_debug"]
                c["A_changed_counts"] += b["counts"] != a["counts"]
                c["A_blocks"] += len(a["allocation141"])
                c["A_forced"] += sum(
                    x["chosen"] is not None for x in a["allocation141"]
                )
                for name, q in (("B", b), ("A", a), ("Ref", ref)):
                    tot[name].update(totals(q))
                if sp != "test":
                    continue
                v = r["extra"]["V"]
                match_v(r, v, gate[l]["choice"])
                c["V_stops"] += v["stop"] == "approximate_halt"
                c["V_saved"] += b["evals"] - v["evals"]
                dv = diff(d, b["best_index"], v["best_index"])
                vd.append(st.mean(dv))
                worst.append(max(dv))
                tot["V"].update(totals(v))
                pairs = r["pairs141"]
                assert (
                    len(pairs) == 4
                    and pairs[0]["order"] == pairs[1]["order"][::-1]
                    and pairs[2]["order"] == pairs[3]["order"][::-1]
                )
                for pair in pairs:
                    aa = pair["arms"]
                    rep = pair["repeat"]
                    for q in aa.values():
                        receipt(q, l, h)
                        counts[sp] += 1
                        counts["paired_timing_receipts"] += 1
                    if pair["kind"] == "BV":
                        assert (
                            set(aa) == {"B", "V"}
                            and same(b, aa["B"])
                            and same(v, aa["V"])
                        )
                        logvb.append(
                            0.5
                            * (
                                math.log(aa["V"]["wall_ns"] / aa["B"]["wall_ns"])
                                + math.log(max(1, cpu(aa["V"])) / max(1, cpu(aa["B"])))
                            )
                        )
                    else:
                        assert set(aa) == {"E", "N", "H"}
                        e, nn, hh = [aa[k] for k in ("E", "N", "H")]
                        for k, q in aa.items():
                            assert same(r["extra"][k], q)
                        c["event_comp"] += 1
                        c["N_E_parity"] += same(nn, e)
                        c["H_N_parity"] += same(hh, nn)
                        fn, fh = nn["frontier141"], hh["frontier141"]
                        assert (
                            not fn["packed"]
                            and fh["packed"]
                            and fn["entries"] == fh["entries"]
                            and fn["reads"] == fh["reads"]
                            and fn["events"] == fh["events"]
                        )
                        assert fn["key_payload_bytes"] == 2 * fh["key_payload_bytes"]
                        for f in (fn, fh):
                            assert (
                                f["peak_entries"] >= f["entries"]
                                and f["peak_capacity"] >= f["capacity"]
                                and f["peak_capacity"] >= f["peak_entries"]
                            )
                        c["N_reads"] += fn["reads"]
                        c["H_reads"] += fh["reads"]
                        c["E_reads"] += e["hint140"]["reads"]
                        c["N_payload_sum"] += fn["key_payload_bytes"]
                        c["H_payload_sum"] += fh["key_payload_bytes"]
                        maxn = max(maxn, fn["peak_capacity_payload"])
                        maxh = max(maxh, fh["peak_capacity_payload"])
                        loghn.append(
                            0.5
                            * (
                                math.log(hh["wall_ns"] / nn["wall_ns"])
                                + math.log(max(1, cpu(hh)) / max(1, cpu(nn)))
                            )
                        )
                        loghe.append(
                            0.5
                            * (
                                math.log(hh["wall_ns"] / e["wall_ns"])
                                + math.log(max(1, cpu(hh)) / max(1, cpu(e)))
                            )
                        )
                        if rep == 0:
                            for k, q in aa.items():
                                tot[k].update(totals(q))
            summary[l] = dict(
                c,
                totals={k: dict(v) for k, v in tot.items()},
                log_HN=st.mean(loghn) if loghn else None,
                log_HE=st.mean(loghe) if loghe else None,
                log_VB=st.mean(logvb) if logvb else None,
                A_degrade=st.mean(ad) if ad else None,
                V_degrade=st.mean(vd) if vd else None,
                V_worst=max(worst) if worst else None,
                N_peak_capacity_payload=maxn,
                H_peak_capacity_payload=maxh,
            )
        out[sp] = summary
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
                counts[sp] += 1
    return nr, games
