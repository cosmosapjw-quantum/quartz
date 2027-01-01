from search_audit149 import *
from learning_audit149 import quality
from x1149 import x, arms
from quartz_mutation_harness_v19 import credit, digest


def diagnostic():
    f = read(D / "DIAGNOSTIC149.json")
    t = read(D / "TRAIN149.json")
    out = {}
    for z in f["results"]:
        l = z["lane"]
        a = z["arm"]
        b = z["reference"]
        s = z["opt"]
        assert z["models"] == {
            k: t["model_hashes"][f"models/{l}/{s}/{m}.bin"]
            for k, m in (("B", b), ("Q", a))
        }
        assert z["models"]["B"] != z["models"]["Q"]
        assert (
            sha(RUN / z["raw"]) == z["raw_sha"]
            and sha(RUN / z["stderr"]) == z["stderr_sha"]
        )
        rr = [json.loads(x) for x in (RUN / z["raw"]).open()]
        assert len(rr) == 4
        c = out.setdefault(a + "vs" + b, C.Counter())
        for g in rr:
            v = g["candidate_wdl"]
            cat = (
                "censored"
                if v is None
                else "win"
                if v == 1
                else "loss"
                if v == -1
                else "draw"
            )
            c["games"] += 1
            c[cat] += 1
            for i, y in enumerate(g["moves"]):
                q = y["receipt"]
                h = g["history"][: g["initial_plies"] + i]
                assert q["best"] == g["history"][g["initial_plies"] + i] and y[
                    "network"
                ] == ("Q" if y["player"] == g["candidate_player"] else "B")
                receipt(q, l, h)
                check_extra(q)
                counts["diagnostic"] += 1
    return {a: dict(c) for a, c in out.items()}


def x1():
    ct = C.Counter()

    def call(h, z, a, b, c, m=None, spec=""):
        x.replay(h, z, a, b, c, m, spec)
        ct["receipts"] += 1
        ct["nn"] += c.get("physical", 0)
        ct["fresh"] += c.get("extra_queries", 0)
        ct["logical"] += c.get("logical133", 0)

    f = read(RUN / "x1_leaf149.json")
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
    p = read(RUN / "x1_memory149.json")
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


from gradient_audit149 import gradient_audit, balanced_audit
from trust_audit149 import main_audit, balanced_trust


def extra_audit():
    h = read(D / "PROFILE149.json")
    for z in h["results"]:
        for f, hh in z["files"].items():
            assert sha(RUN / f) == hh
        if z["status"] != "PASS":
            continue
        path = RUN / "heaptrack" / z["lane"] / z["arm"] / "raw.jsonl"
        rr = [json.loads(x) for x in path.open() if x.startswith("{")]
        assert len(rr) == 4
        for r in rr:
            q = r["receipt"]
            assert q["cap"] == 256 and q["arm"] == z["arm"]
            receipt(q, z["lane"], r["history"])
            check_extra(q)
            counts["profile_receipts"] += 1
    for p in h["parity"]:

        def load0(a):
            return [
                json.loads(x)
                for x in (RUN / "heaptrack" / p["lane"] / a / "raw.jsonl").open()
                if x.startswith("{")
            ]

        for a in ("BV", "DV"):
            for x, y in zip(load0("CA"), load0(a)):
                assert x["history"] == y["history"] and x["family"] == y["family"]
                for k in (
                    "best_debug",
                    "counts",
                    "q_est",
                    "evals",
                    "visits",
                    "facts",
                    "bounds",
                    "expansion145",
                    "interior144",
                    "encoded_bytes",
                ):
                    assert x["receipt"][k] == y["receipt"][k]
    n = read(D / "NN7_149.json")
    e = read(D / "ENGINES149.json")
    out = {}
    for k, z in n["results"].items():
        assert sha(e["external"][k]["path"]) == z["model_sha"]
        if z["status"] != "PASS":
            out[k] = dict(status=z["status"], error=z["error"])
            continue
        assert len(z["games"]) == 2 and {r["x_black"] for r in z["games"]} == {
            True,
            False,
        }
        for r in z["games"]:
            board = [0] * 49
            pl = 1
            for i in n["opening"]["moves"]:
                assert board[i] == 0
                board[i] = pl
                pl = -pl
            win = 0

            def won(m, player):
                x, y = divmod(m, 7)
                for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                    c = 1
                    for sign in (-1, 1):
                        i, j = x + sign * dx, y + sign * dy
                        while 0 <= i < 7 and 0 <= j < 7 and board[i * 7 + j] == player:
                            c += 1
                            i += sign * dx
                            j += sign * dy
                    if c >= 4:
                        return True
                return False

            for j, q in enumerate(r["moves"]):
                assert win == 0 and not q.get("illegal") and not q.get("server_restart")
                m = q["best"]
                assert 0 <= m < 49 and board[m] == 0
                assert q["side"] == ("X" if ((pl == 1) == r["x_black"]) else "Y")
                board[m] = pl
                if won(m, pl):
                    win = pl
                    assert j == len(r["moves"]) - 1
                pl = -pl
                counts["nn7_moves"] += 1
            assert win or all(board)
            score = 0.5 if not win else float((win == 1) == r["x_black"])
            assert score == r["x_score"]
            for a in ("X", "Y"):
                ms = [q for q in r["moves"] if q["side"] == a]
                assert r["agg"][a]["moves"] == len(ms) and r["agg"][a]["rows"] == sum(
                    q["rows"] for q in ms
                )
            counts["nn7_games"] += 1
        out[k] = dict(
            status="PASS",
            games=2,
            score=st.mean(r["x_score"] for r in z["games"]),
            rows={a: sum(r["agg"][a]["rows"] for r in z["games"]) for a in ("X", "Y")},
        )
    return dict(profile=h, nn7=out)


from value_audit149 import audit_value


def probes():
    p = read(D / "PROBE149.json")
    out = {}
    for z in p["results"]:
        l = z["lane"]
        assert (
            sha(RUN / z["raw"]) == z["raw_sha"]
            and sha(RUN / z["stderr"]) == z["stderr_sha"]
        )
        rs = [json.loads(x) for x in (RUN / z["raw"]).open()]
        assert len(rs) == len(z["rows"]) == 96
        for r, s in zip(rs, z["rows"]):
            assert r["family"] == s["family"] and r["history"] == s["history"]
            b, f = r["PB"], r["PF"]
            for q in (b, f):
                receipt(q, l, r["history"])
                check_extra(q)
                counts["probe_receipts"] += 1
            assert (
                s["evals"] == [b["evals"], f["evals"]]
                and s["matched"] == (b["evals"] == f["evals"])
                and s["changed"] == (b["best"] != f["best"])
            )
            if b["allocation141"]:
                u, v = b["allocation141"][0], f["allocation141"][0]
                assert all(
                    u[k] == v[k]
                    for k in (
                        "rows",
                        "scores",
                        "chosen",
                        "horizon",
                        "prefix_calls",
                        "prefix_visits",
                        "intervention",
                    )
                )
                if v["intervention"] is not None:
                    assert v["actual_steps"] == [v["intervention"]] * 4
            if s["values"] is not None:
                st0 = replay(GAMES[l], r["history"])
                vv = s["values"]
                if l in ("tictactoe", "hex5"):
                    assert vv == {
                        str(a): v for a, v in zip(st0.legal_actions(), minimax(st0))
                    }
                elif l == "gravity_connect4":
                    from external149 import c4

                    assert c4(r)["values"] == vv
                assert s["regret"] == [
                    max(vv.values()) - vv[str(q["best"])] for q in (b, f)
                ]
                counts["probe_exact_roots"] += 1
        out[l] = p["summary"][l]
    return out


from decision_audit149 import audit_new, exact_prior, late_audit


def main():
    data, s = scan()
    print("SEARCH AUDIT COMPLETE", dict(counts), flush=True)
    nr, game = additional()
    q = quality(data, nr, game)
    gg = gradient_audit(data)
    tt = main_audit(data)
    vl = audit_value(data)
    hm = audit_new(data)
    bb = balanced_audit()
    bt = balanced_trust()
    xx = x1()
    diag = diagnostic()
    ep = extra_audit()
    pr = probes()
    late = late_audit(data)
    exact = exact_prior(data)
    print("LEARNING AUDIT COMPLETE", dict(counts), "H/M", hm["per_arm"], flush=True)
    w = read(D / "MATHHARNESS149.json")
    p = w["seq149_proposal"]
    before = p["masses"].copy()
    assert not p["events"]
    src = sha(D / "RUN_TEST149.json")
    vs = sha(D / "VALIDATE149.json")
    costs = {}
    for a, b, kind in (
        ("CA", "OS", "compact_capture_cost"),
        ("BV", "CA", "borrowed_receipt_cost"),
        ("DV", "BV", "duplicate_export_cost"),
    ):
        key = a + "vs" + b
        z = mean_group({l: -v["log_cost"][key] for l, v in s["test"].items()})
        assert credit(p, kind, a, b, z, src)
        costs[key] = z
    ab = {}
    for a, k, kind in (
        ("A", "C", "equal_call_feedback"),
        ("AH", "CH", "switching_feedback"),
    ):
        blocks = mean_group(
            {
                l: -z["allocation_degrade"][a]
                for l, z in s["test"].items()
                if z.get(a + "_changed_C", 0)
                and z.get(a + "_informative", 0)
                and a in z["allocation_degrade"]
            }
        )
        if blocks:
            assert credit(p, kind, a, k, blocks, src)
            ab[a] = blocks
    blocks = {}
    auxblocks = {}
    for a, b, k in (
        ("J", "B", "ordinary_states"),
        ("E", "J", "exact_state_selection"),
        ("X", "E", "same_state_exact_value"),
        ("P", "X", "same_state_exact_policy"),
        ("S", "P", "soft_support"),
        ("S5", "S", "soft_half"),
        ("U", "X", "value_only_aux"),
        ("G", "U", "protected_step"),
        ("D", "B", "stable_root"),
        ("T", "D", "strict_trust"),
        ("R", "T", "relaxed_trust"),
        ("L", "R", "inner_grid"),
        ("K", "L", "inner_one_shot"),
        ("H", "K", "historical_gate"),
        ("M", "K", "paired_regret_guard"),
        ("EA", "BA", "adam_raw_aux"),
        ("XA", "EA", "adam_exact_label"),
    ):
        key = a + "vs" + b
        z = mean_group({l: q["gains"][l][key] for l in q["active"][key]})
        if z:
            assert credit(p, k, a, b, z, vs)
            blocks[key] = z
        auxblocks[key] = mean_group(
            {
                l: q["aux_gains"][l][key]["mse_gain"]
                for l in q["active"][key]
                if key in q["aux_gains"][l]
            }
        )
    # Separate explicit engineering axes: real matched-step optimizer CPU, not
    # root quality or strength. No reused old trial outcomes are credited.
    t = read(D / "TRAIN149.json")
    learner_cost = {}
    for a, b, name in (("K", "L", "COST_K"), ("H", "K", "COST_H")):
        vals = {}
        for l, z in t["lanes"].items():
            if not z["aux"]["retained"]:
                continue
            vals[l] = st.mean(
                math.log(ss[b]["train_cpu_ns"] / ss[a]["train_cpu_ns"])
                for ss in z["seeds"].values()
            )
        z = mean_group(vals)
        assert credit(p, "learner_cost_only", name, b, z, sha(D / "TRAIN149.json"))
        learner_cost[name] = z
    # Exact prior decision regret separate from MCTS actual choice and finite teacher loss.
    z = mean_group(
        {
            l: rs["K"]["prior_regret"] - rs["M"]["prior_regret"]
            for l, rs in exact.items()
            if l in q["active"]["MvsK"]
        }
    )
    if z:
        assert credit(
            p, "exact_prior_decision", "ROBUST", "K", z, sha(D / "EXTERNAL149.json")
        )
    assert sum(w["bank"].values()) == 16384
    total = sum(
        counts[k]
        for k in (
            "train",
            "calibration",
            "acceptance",
            "test",
            "neural",
            "arena",
            "arena_native",
            "diagnostic",
            "balanced_receipts",
            "profile_receipts",
            "probe_receipts",
        )
    )
    out = dict(
        counts=dict(counts),
        native_execution_receipts=total,
        x1=xx,
        search=s,
        quality=q,
        diagnostic=diag,
        gradient=gg,
        trust=tt,
        value=vl,
        decision=hm,
        balanced=bb,
        balanced_trust=bt,
        late_balanced=late,
        exact_prior=exact,
        external_pilots=ep,
        probe=pr,
        cost_blocks=costs,
        A_blocks=ab,
        teacher_blocks=blocks,
        aux_mse_blocks=auxblocks,
        learner_cost=learner_cost,
        exact_prior_credit=z,
        weight_before=before,
        weight_after=p["masses"],
        credits=len(p["events"]),
        blocks=sum(e["n"] for e in p["events"]),
        scope="Independent actual receipt and full CA/BV/DV output parity, matched clocks/profile; actual H/M equation and historical feature fit, exact source and interval delta audit, L/K separate trajectory replays; actual prior regret on new exact test roots, balanced small domains, actual probe and external games. Distinct cost-only credit axes, no historical/alias/censored or reused diagnostic strength.",
    )
    write(D / "AUDIT149.json", out)
    write(D / "MATHHARNESS149.json", w)
    print("AUDIT", total, dict(counts), flush=True)
    print(
        "COST",
        costs,
        "TEACHER",
        blocks,
        "LEARNER_COST",
        learner_cost,
        "EXACT_PRIOR_CREDIT",
        z,
        flush=True,
    )
    print(
        "ARENA",
        {k: (v["total"], v["active"]) for k, v in q["arenas"].items()},
        "DIAG",
        diag,
        flush=True,
    )
    print("H/M", hm["per_arm"], "PROBE", pr, flush=True)
    print("WEIGHTS", before, p["masses"], flush=True)


if __name__ == "__main__":
    main()
