from checkpoint141 import *
from metrics141 import load, check140, common, regret, group, sem, cpu, work
from model141 import rowcheck
from external141 import replay, pyspiel
import collections as C, statistics as st, math

P = read(D / "PLAN141.json")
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


def kg_check(q):
    steps = q["allocation141"]
    assert [x["t"] for x in steps] in ([], [12, 13, 14, 15])
    if steps:
        assert q["arm"] == "A"
    for x in steps:
        rows = x["rows"]
        sc = []
        for i, (n, mu, known, m, prior) in enumerate(rows):
            assert n >= 0 and -1.000001 <= mu <= 1.000001 and prior >= 0
            assert abs(m - (known if known is not None else n * mu / (n + 2))) < 1e-12
            o = max([-1.0] + [v[3] for j, v in enumerate(rows) if j != i])
            if known is not None:
                g = 0.0
            else:
                pp = (1 + m) / 2
                up = (n * mu + 1) / (n + 3)
                dn = (n * mu - 1) / (n + 3)
                g = max(0.0, pp * max(up, o) + (1 - pp) * max(dn, o) - max(m, o))
            sc.append(g)
        assert max([0.0] + [abs(a - b) for a, b in zip(sc, x["scores"])]) < 1e-12
        # Native floating ties may differ at roundoff; chosen must be maximizer to tolerance.
        c = x["chosen"]
        assert (c is not None) == (max(sc, default=0) > 1e-12)
        if c is not None:
            assert sc[c] >= max(sc) - 1e-12 and c == x["actual"]
        assert 0 <= x["actual"] < len(rows) and x["debit"] in (0, 1)
        counts["kg_steps"] += 1
        counts["forced_steps"] += c is not None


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


def audit_search():
    data = {}
    out = {}
    gate = read(D / "STOP141.json")
    old_sha = {}
    for sp, n in (
        ("train", 96),
        ("calibration", 24),
        ("cal_small", 24),
        ("test", 24),
        ("test_small", 24),
    ):
        rows, man = load_pass(sp, 23)
        assert len(rows) == 23 * n
        if "small" in sp:
            hh = {v["lane"]: v["old_model_sha"] for v in man["results"]}
            assert all(hh.values())
            if old_sha:
                assert hh == old_sha
            old_sha = hh
        data[sp] = by_lane(rows)
        summary = {}
        for l, rs in data[sp].items():
            assert (
                sorted(r["family"] for r in rs)
                == P[
                    (
                        "calibration"
                        if sp == "cal_small"
                        else "test"
                        if sp == "test_small"
                        else sp
                    )
                    + "_seeds"
                ]
            )
            rec = dict(
                roots=len(rs),
                stops=0,
                saved=0,
                quality={a: C.Counter() for a in ("B", "V", "A", "Ref")},
                totals={a: C.Counter() for a in ("B", "V", "A", "E", "N", "J", "Ref")},
                pairs=0,
                event_matches=0,
                event_semantic=0,
                event_root_parity=0,
                forced=0,
                kg=0,
                decision_spread=[],
                v_degrade=[],
                a_degrade=[],
                v_worst=[],
                log_VB=[],
                log_NE=[],
                hint_E_reads=0,
                event_N_reads=0,
                watch_entries=0,
                watch_payload=0,
                events=0,
            )
            kind = "small" if "small" in sp else "native"
            for r in rs:
                rowcheck(r)
                qs = (
                    [r["B"], r["J"]]
                    + ([r["reference"]] if r["reference"] else [])
                    + list(r["extra"].values())
                )
                common(qs)
                for q in qs:
                    receipt(q, l, r["history"])
                    counts[sp] += 1
                if sp == "train":
                    assert not r["pairs141"] and not r["decision141"]
                    continue
                d = labels(r, sp)
                b = r["B"]
                a = r["extra"]["A"]
                ref = r["reference"]
                kg_check(a)
                rec["forced"] += sum(
                    x["chosen"] is not None for x in a["allocation141"]
                )
                rec["kg"] += len(a["allocation141"])
                rec["decision_spread"].extend(abs(v[0] - v[1]) for v in d.values())
                for k, q in (("B", b), ("J", r["J"]), ("A", a), ("Ref", ref)):
                    rec["totals"][k].update(totals(q))
                for k, q in (("B", b), ("A", a), ("Ref", ref)):
                    v = loss(d, q["best_index"])
                    rec["quality"][k].update(loss=v, above01=int(v > 0.1 + 1e-9))
                rec["a_degrade"].append(
                    st.mean(diff(d, b["best_index"], a["best_index"]))
                )
                if sp.startswith("test"):
                    v = r["extra"]["V"]
                    match_v(r, v, gate[kind][l]["choice"])
                    assert v["best_index"] in d
                    rec["stops"] += v["stop"] == "approximate_halt"
                    rec["saved"] += b["evals"] - v["evals"]
                    lv = loss(d, v["best_index"])
                    rec["quality"]["V"].update(loss=lv, above01=int(lv > 0.1 + 1e-9))
                    dv = diff(d, b["best_index"], v["best_index"])
                    rec["v_degrade"].append(st.mean(dv))
                    rec["v_worst"].append(max(dv))
                    rec["totals"]["V"].update(totals(v))
                    pairs = r["pairs141"]
                    assert len(pairs) == (4 if sp == "test" else 2)
                    for pair in pairs:
                        k = pair["kind"]
                        aa = pair["arms"]
                        rep = pair["repeat"]
                        assert set(pair["order"]) == set(aa)
                        if k == "BV":
                            assert same(b, aa["B"]) and same(v, aa["V"])
                            rec["log_VB"].append(
                                0.5
                                * (
                                    math.log(aa["V"]["wall_ns"] / aa["B"]["wall_ns"])
                                    + math.log(
                                        max(1, cpu(aa["V"])) / max(1, cpu(aa["B"]))
                                    )
                                )
                            )
                        else:
                            e, n = aa["E"], aa["N"]
                            assert same(r["extra"]["E"], e) and same(r["extra"]["N"], n)
                            # No assumed parity; measure actual result.
                            rec["event_matches"] += e["best_debug"] == n["best_debug"]
                            rec["event_semantic"] += same(e, n)
                            rec["log_NE"].append(
                                0.5
                                * (
                                    math.log(n["wall_ns"] / e["wall_ns"])
                                    + math.log(max(1, cpu(n)) / max(1, cpu(e)))
                                )
                            )
                            f = n["frontier141"]
                            assert (
                                f
                                and f["checks"] == n["hint140"]["checks"]
                                and f["entries"] <= f["capacity"]
                            )
                            rec["hint_E_reads"] += e["hint140"]["reads"]
                            rec["event_N_reads"] += f["reads"]
                            rec["watch_entries"] += f["entries"]
                            rec["watch_payload"] += f["key_payload_bytes"]
                            rec["events"] += f["events"]
                            if rep == 0:
                                rec["event_root_parity"] += same(e, n)
                                rec["totals"]["E"].update(totals(e))
                                rec["totals"]["N"].update(totals(n))
                        for q in aa.values():
                            receipt(q, l, r["history"])
                            counts[sp] += 1
                            counts["paired_timing_receipts"] += 1
                        rec["pairs"] += 1
                    assert pairs[0]["order"] == pairs[1]["order"][::-1]
                    if sp == "test":
                        assert pairs[2]["order"] == pairs[3]["order"][::-1]
            for k in (
                "decision_spread",
                "a_degrade",
                "v_degrade",
                "v_worst",
                "log_VB",
                "log_NE",
            ):
                xs = rec.pop(k)
                rec[k + "_mean"] = st.mean(xs) if xs else None
                rec[k + "_max"] = max(xs) if xs else None
            summary[l] = rec
        out[sp] = summary
    # Recompute the gate selection using exact same predeclared condition from independent scan.
    for sp, kind in (("calibration", "native"), ("cal_small", "small")):
        for l, rs in data[sp].items():
            opts = []
            for t in P["stop_slots"]:
                for share in P["stop_shares"]:
                    ns = sv = 0
                    ds = []
                    worst = []
                    base = []
                    halt = []
                    for r in rs:
                        d = {v["index"]: v["values"] for v in r["decision141"]}
                        b = r["B"]
                        z = expected(r, dict(slot=t, share=share))
                        i = b["best_index"]
                        j = r["legal_debug"].index(z["best_debug"]) if z else i
                        dv = diff(d, i, j)
                        ds.append(st.mean(dv))
                        base.append(loss(d, i))
                        halt.append(loss(d, j))
                        if z:
                            ns += 1
                            sv += b["evals"] - z["evals"]
                            worst.append(max(dv))
                    opts.append(
                        dict(
                            slot=t,
                            share=share,
                            stops=ns,
                            saved=sv,
                            mean_degradation=st.mean(ds),
                            worst_stopped=max(worst, default=0.0),
                            mean_base_loss=st.mean(base),
                            mean_halt_loss=st.mean(halt),
                            eligible=ns >= 4
                            and sv > 0
                            and st.mean(ds) <= 0.02 + 1e-9
                            and max(worst, default=0.0) <= 0.1 + 1e-9,
                        )
                    )
            good = [v for v in opts if v["eligible"]]
            selected = (
                max(
                    good,
                    key=lambda v: (
                        v["saved"],
                        -v["mean_degradation"],
                        v["share"],
                        -v["slot"],
                    ),
                )
                if good
                else None
            )
            assert (
                opts == gate[kind][l]["candidates"]
                and selected == gate[kind][l]["choice"]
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
            counts["neural"] += 1
    for sp, n in (("arena", 46), ("arena_native", 23), ("arena_small", 23)):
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
                    "V" if sp != "arena" and z["network"] == "Q" else "B"
                )
                assert z["player"] == (1 if len(h) % 2 == 0 else -1)
                receipt(q, g["lane"], h)
                counts[sp] += 1
    return nr, games
