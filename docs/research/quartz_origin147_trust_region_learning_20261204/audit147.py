from search_audit147 import *
from learning_audit147 import quality
from x1147 import x, arms
from quartz_mutation_harness_v17 import credit, digest


def diagnostic():
    f = read(D / "DIAGNOSTIC147.json")
    t = read(D / "TRAIN147.json")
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

    f = read(RUN / "x1_leaf147.json")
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
    p = read(RUN / "x1_memory147.json")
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


from gradient_audit147 import gradient_audit, balanced_audit
from trust_audit147 import main_audit, balanced_trust


def extra_audit():
    h = read(D / "PROFILE147.json")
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

        for x, y in zip(load0("LX"), load0("TL")):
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
    n = read(D / "NN7_147.json")
    e = read(D / "ENGINES147.json")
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


def main():
    data, s = scan()
    print("SEARCH AUDIT COMPLETE", dict(counts), flush=True)
    nr, game = additional()
    q = quality(data, nr, game)
    gg = gradient_audit(data)
    tt = main_audit(data)
    bb = balanced_audit()
    bt = balanced_trust()
    xx = x1()
    diag = diagnostic()
    ep = extra_audit()
    print("LEARNING AUDIT COMPLETE", dict(counts), "TRUST", tt, flush=True)
    w = read(D / "MATHHARNESS147.json")
    p = w["seq147_proposal"]
    before = p["masses"].copy()
    assert not p["events"]
    src = sha(D / "RUN_TEST147.json")
    vs = sha(D / "VALIDATE147.json")
    costs = {}
    for a, b, kind in (
        ("OS", "M0", "observer_cost"),
        ("LX", "OS", "lazy_capture_cost"),
        ("TL", "LX", "token_cost"),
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
    # AC with no active intervention is an actual repeat of B, not independent strength credit.
    blocks = {}
    auxblocks = {}
    for a, b, k in (
        ("J", "B", "ordinary_states"),
        ("E", "J", "exact_state_selection"),
        ("X", "E", "same_state_exact_value"),
        ("P", "X", "same_state_exact_policy"),
        ("S", "P", "soft_support"),
        ("U", "X", "value_only_aux"),
        ("G", "U", "protected_step"),
        ("D", "B", "stable_root"),
        ("T", "D", "strict_trust"),
        ("R", "T", "relaxed_trust"),
        ("XA", "BA", "adam_aux"),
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
        balanced=bb,
        balanced_trust=bt,
        external_pilots=ep,
        cost_blocks=costs,
        A_blocks=ab,
        teacher_blocks=blocks,
        aux_mse_blocks=auxblocks,
        weight_before=before,
        weight_after=p["masses"],
        credits=len(p["events"]),
        blocks=sum(e["n"] for e in p["events"]),
        scope="Independent typed rule/fact replay, actual boundary token vs eager/lazy entire records, real paired timing and heap profiles; actual finite trust trials and independent replay, model hashes and NumPy forward; separate balanced exact TTT and all four NN7 pilot; no inactive AC/V, historical, diagnostic or alias strength credit.",
    )
    write(D / "AUDIT147.json", out)
    write(D / "MATHHARNESS147.json", w)
    print("AUDIT", total, counts, "X1", xx, flush=True)
    print("COST", costs, "A", ab, "TEACHER", blocks, "AUX", auxblocks, flush=True)
    print(
        "ARENA",
        {k: (v["total"], v["active"]) for k, v in q["arenas"].items()},
        "DIAG",
        diag,
        flush=True,
    )
    print(
        "TRUST",
        tt,
        "BALANCED",
        {
            k: {a: z["macro_mse"] for a, z in v.items()}
            for k, v in bb["results"].items()
        },
        "NN7",
        ep["nn7"],
        flush=True,
    )
    print("WEIGHTS", before, p["masses"], flush=True)


if __name__ == "__main__":
    main()
