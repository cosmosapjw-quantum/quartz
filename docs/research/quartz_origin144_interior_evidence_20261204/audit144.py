from search_audit144 import *
from learning_audit144 import quality
from x1144 import x, arms
from quartz_mutation_harness_v14 import credit, digest


def diagnostic():
    f = read(D / "DIAGNOSTIC144.json")
    t = read(D / "TRAIN144.json")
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

    f = read(RUN / "x1_leaf144.json")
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
    p = read(RUN / "x1_memory144.json")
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
    print("SEARCH AUDIT COMPLETE", dict(counts), flush=True)
    nr, game = additional()
    q = quality(data, nr, game)
    print("LEARN AUDIT COMPLETE", dict(counts), flush=True)
    xx = x1()
    diag = diagnostic()
    w = read(D / "MATHHARNESS144.json")
    p = w["seq144_proposal"]
    before = p["masses"].copy()
    assert not p["events"]
    src = sha(D / "RUN_TEST144.json")
    vs = sha(D / "VALIDATE144.json")
    costs = {}
    for a, b, kind in (
        ("M0", "B", "manual_loop_cost"),
        ("O", "M0", "observer_cost"),
        ("S", "B", "final_scan_cost"),
    ):
        key = a + "vs" + b
        z = mean_group({l: -v["log_cost"][key] for l, v in s["test"].items()})
        assert credit(p, kind, a, b, z, src)
        costs[key] = z
    # Independent acceptance failure, not a new test of an inactive deployment.
    stop = read(D / "STOP144.json")["native"]
    rejected = {
        l: z["acceptance"] for l, z in stop.items() if z["fit"] and not z["choice"]
    }
    violations = mean_group(
        {
            l: -max(z["worst"] - 0.1, 0.0) - max(z["mean_degrade"] - 0.02, 0.0)
            for l, z in rejected.items()
            if z["violations"]
        }
    )
    if violations:
        assert credit(
            p,
            "risk_acceptance_failure",
            "V",
            "B",
            violations,
            sha(D / "RUN_ACCEPTANCE144.json"),
        )
    ab = mean_group(
        {
            l: -z["A_C_degrade"]
            for l, z in s["test"].items()
            if z.get("A_changed_best_C", 0)
            and z.get("A_C_informative", 0)
            and z["A_C_degrade"] is not None
        }
    )
    if ab:
        assert credit(p, "equal_call_net_block", "A", "C", ab, src)
    blocks = {}
    auxblocks = {}
    # Distinct same-state contrasts, not competing repeated credits for model aliases.
    for a, b, k in (
        ("R", "B", "root_correction"),
        ("I", "B", "additional_states"),
        ("X", "I", "same_state_exact_value"),
        ("P", "X", "same_state_exact_policy"),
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
        )
    )
    out = dict(
        counts=dict(counts),
        native_execution_receipts=total,
        x1=xx,
        search=s,
        quality=q,
        diagnostic=diag,
        cost_blocks=costs,
        V_rejected=rejected,
        V_violation_blocks=violations,
        A_blocks=ab,
        teacher_blocks=blocks,
        aux_mse_blocks=auxblocks,
        weight_before=before,
        weight_after=p["masses"],
        credits=len(p["events"]),
        blocks=sum(e["n"] for e in p["events"]),
        scope="Independent exact proof replay, TTT/Hex/C4 rule and feature verification, bounded interior minimax, same-state I/X/P record hashes and cluster weights, NumPy forward and root/aux loss. Separate root learning gain and auxiliary exact MSE. Observer-only matched loop timing includes audit; export clocks separate. Historical/alias/diagnostic/censored/flat reference excluded from inappropriate credit.",
    )
    write(D / "AUDIT144.json", out)
    write(D / "MATHHARNESS144.json", w)
    print("AUDIT", total, counts, "X1", xx, flush=True)
    print(
        "COST",
        costs,
        "V",
        rejected,
        "A",
        ab,
        "TEACHER",
        blocks,
        "AUX",
        auxblocks,
        flush=True,
    )
    print(
        "ARENA",
        {k: (v["total"], v["active"]) for k, v in q["arenas"].items()},
        "DIAG",
        diag,
        flush=True,
    )
    print("WEIGHTS", before, p["masses"], flush=True)


if __name__ == "__main__":
    main()
