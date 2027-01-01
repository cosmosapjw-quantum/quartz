from search_audit143 import *
from learning_audit143 import quality
from x1143 import x, arms
from quartz_mutation_harness_v13 import credit, digest


def diagnostic():
    f = read(D / "DIAGNOSTIC143.json")
    t = read(D / "TRAIN143.json")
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

    f = read(RUN / "x1_leaf143.json")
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
    p = read(RUN / "x1_memory143.json")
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
    w = read(D / "MATHHARNESS143.json")
    p = w["seq143_proposal"]
    before = p["masses"].copy()
    assert not p["events"]
    src = sha(D / "RUN_TEST143.json")
    vs = sha(D / "VALIDATE143.json")
    # Same trace and actual measured observer cost; no assertion of equal CPU.
    costs = {}
    for a in ("S", "O"):
        b = mean_group(
            {
                l: -z["log_cost"][a]
                for l, z in s["test"].items()
                if z[a + "_parity"] == z["roots"]
            }
        )
        assert credit(p, "same_trace_cost", a, "B", b, src)
        costs[a] = b
    # Holdout risk violations penalized. Positive credit only where informative
    # stopped roots exist and actual quality tolerance survives; avoid rewarding
    # the saturated fixed budget on a completely flat reference.
    violations = mean_group(
        {
            l: -max(z["V_worst"] - 0.1, 0.0) - max(z["V_degrade"] - 0.02, 0.0)
            for l, z in s["test"].items()
            if z.get("V_violations", 0)
        }
    )
    if violations:
        assert credit(p, "risk_proxy_violation", "V", "B", violations, src)
    informative = mean_group(
        {
            l: math.log(z["totals"]["B"]["evals"] / max(1, z["totals"]["V"]["evals"]))
            for l, z in s["test"].items()
            if z.get("V_stops", 0)
            and z.get("V_informative_stops", 0) >= 4
            and not z.get("V_violations", 0)
            and z["V_degrade"] <= 0.02
        }
    )
    if informative:
        assert credit(p, "risk_proxy_informative", "V", "B", informative, src)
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
        assert credit(p, "equal_call_block", "A", "C", ab, src)
    blocks = {}
    for a in ("S25", "O25", "OC", "OV", "O100", "T"):
        # Same model hashes across all lanes and both seeds => alias; don't recredit.
        if a != "T" and any(
            all(
                q["aliases"][l].get(a + "vsB", False)
                == q["aliases"][l].get(b + "vsB", False)
                and all(
                    sha(RUN / "models" / l / str(s0) / (a + ".bin"))
                    == sha(RUN / "models" / l / str(s0) / (b + ".bin"))
                    for s0 in P["optimizer_seeds"]
                )
                for l in P["lanes"]
            )
            for b in blocks
        ):
            continue
        k = a + "vsB"
        b = mean_group({l: q["gains"][l][k] for l in q["active"][k]})
        if not b:
            continue
        assert credit(
            p,
            "time_target_learning" if a == "T" else "single_trace_learning",
            a,
            "B",
            b,
            vs,
        )
        blocks[a] = b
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
        V_violation_blocks=violations,
        V_informative_blocks=informative,
        A_blocks=ab,
        teacher_blocks=blocks,
        weight_before=before,
        weight_after=p["masses"],
        credits=len(p["events"]),
        blocks=sum(e["n"] for e in p["events"]),
        scope="actual native search executions; B alias in teacher record not double counted. Independent serialized exact facts/OpenSpiel, risk prefix formula, adaptive block and actual matched calls, NumPy loss and model parity. Flat reference does not earn risk credit; diagnostic/censored/alias/historical excluded. Time-target comparison not exact CPU equality.",
    )
    write(D / "AUDIT143.json", out)
    write(D / "MATHHARNESS143.json", w)
    print("AUDIT", total, counts, "X1", xx, flush=True)
    print(
        "COST",
        costs,
        "V",
        violations,
        informative,
        "A",
        ab,
        "TEACHER",
        blocks,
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
