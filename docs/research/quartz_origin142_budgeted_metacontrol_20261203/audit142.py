from search_audit142 import *
from learning_audit142 import quality
from a1audit142 import main as a1_main
from x1142 import x, arms
from quartz_mutation_harness_v12 import credit, digest


def diagnostic():
    f = read(D / "DIAGNOSTIC142.json")
    t = read(D / "TRAIN142.json")
    out = {}
    for z in f["results"]:
        l = z["lane"]
        a = z["arm"]
        s = z["opt"]
        assert z["models"] == {
            k: t["model_hashes"][f"models/{l}/{s}/{m}.bin"]
            for k, m in (("K", "K"), ("Q", a))
        }
        assert (
            sha(RUN / z["raw"]) == z["raw_sha"]
            and sha(RUN / z["stderr"]) == z["stderr_sha"]
        )
        rr = [json.loads(x) for x in (RUN / z["raw"]).open()]
        assert len(rr) == 4
        c = out.setdefault(a, C.Counter())
        alias = z["models"]["K"] == z["models"]["Q"]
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
            c["alias_games"] += alias
            for i, y in enumerate(g["moves"]):
                q = y["receipt"]
                h = g["history"][: g["initial_plies"] + i]
                assert q["best"] == g["history"][g["initial_plies"] + i] and y[
                    "network"
                ] == ("Q" if y["player"] == g["candidate_player"] else "B")
                receipt(q, l, h)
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

    f = read(RUN / "x1_leaf142.json")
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
    p = read(RUN / "x1_memory142.json")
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
    data, s = audit_search()
    nr, game = additional()
    q = quality(data, nr, game)
    xx = x1()
    diag = diagnostic()
    a1 = a1_main()
    w = read(D / "MATHHARNESS142.json")
    p = w["seq142_proposal"]
    before = p["masses"].copy()
    assert not p["events"]
    src = sha(D / "RUN_TEST142.json")
    vs = sha(D / "VALIDATE142.json")
    event = mean_group(
        {
            l: -z["log_HN"]
            for l, z in s["test"].items()
            if z["H_N_parity"] == z["event_comp"]
        }
    )
    if event:
        assert credit(p, "matched_packed_cost", "H", "N", event, src)
    vb = mean_group(
        {
            l: (
                -max(0.0, z["V_worst"] - 0.1) - max(0.0, z["V_degrade"] - 0.02)
                if z["V_worst"] > 0.1 + 1e-9 or z["V_degrade"] > 0.02 + 1e-9
                else math.log(
                    z["totals"]["B"]["evals"] / max(1, z["totals"]["V"]["evals"])
                )
            )
            for l, z in s["test"].items()
            if z.get("V_stops", 0)
        }
    )
    if vb:
        assert credit(p, "frozen_native_stop", "V", "B", vb, src)
    ab = mean_group(
        {
            l: -z["A_degrade"]
            - 0.1
            * (z["totals"]["A"]["evals"] - z["totals"]["B"]["evals"])
            / max(1, z["totals"]["B"]["evals"])
            for l, z in s["test"].items()
            if z.get("A_forced", 0)
        }
    )
    if ab:
        assert credit(p, "block_value_proxy", "A4", "B", ab, src)
    blocks = {}
    # D and DV are identical here; DP is a cheap B alias. Do not duplicate credit.
    for a in ("A25", "D", "W0vsB"):
        b = mean_group({l: q["gains"][l][a] for l in q["active"][a]})
        if not b:
            continue
        k, ref = ("W0", "B") if a == "W0vsB" else (a, "K")
        assert credit(
            p,
            "weighted_cheap_teacher" if a == "W0vsB" else "equal_debit_teacher",
            k,
            ref,
            b,
            vs,
        )
        blocks[a] = b
    pilot = [a1["models"][m]["C3LI:A1"] for m in P["a1_models"]]
    # Shared opening families across models: one descriptive game-family block.
    b = {
        "gomoku7": st.mean(
            -math.log(z["ratio"]) if z["score"] >= 0.45 else -(0.45 - z["score"])
            for z in pilot
        )
    }
    assert credit(
        p, "historical_anchor_pilot", "C3LI", "A1", b, digest(a1["source_sha"])
    )
    assert sum(w["bank"].values()) == 16384
    total = sum(
        counts[k]
        for k in (
            "train",
            "calibration",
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
        a1=a1,
        event_blocks=event,
        V_blocks=vb,
        A4_blocks=ab,
        teacher_blocks=blocks,
        weight_before=before,
        weight_after=p["masses"],
        credits=len(p["events"]),
        blocks=sum(e["n"] for e in p["events"]),
        scope="unique native actual search receipts excluding explicit alias/extra exports; independent serialized facts/OpenSpiel subset, fresh successor proxy, NumPy checkpoint loss; independent A1 legal/win replay and physical rows. No diagnostic strength or historical replay credit; correlated models one descriptive game-family block.",
    )
    write(D / "AUDIT142.json", out)
    write(D / "MATHHARNESS142.json", w)
    print("AUDIT", total, counts, "X1", xx, flush=True)
    print("EVENT", event, "V", vb, "A4", ab, "TEACHER", blocks, flush=True)
    print(
        "ARENA",
        {k: (v["total"], v["active"]) for k, v in q["arenas"].items()},
        "DIAG",
        diag,
        flush=True,
    )
    print(
        "A1",
        a1["counts"],
        {
            k: {
                c: {
                    x: y
                    for x, y in z.items()
                    if x
                    in (
                        "score",
                        "ratio",
                        "score_lb95_bootstrap",
                        "ratio_ub95_bootstrap",
                        "historical_numeric_gate",
                    )
                }
                for c, z in v.items()
            }
            for k, v in a1["models"].items()
        },
        flush=True,
    )
    print("WEIGHTS", before, p["masses"], flush=True)


if __name__ == "__main__":
    main()
