from search_audit141 import *
from learning_audit141 import quality
from x1141 import x, arms
from quartz_mutation_harness_v11 import credit, digest


def diagnostic():
    f = read(D / "DIAGNOSTIC141.json")
    t = read(D / "TRAIN141.json")
    out = {}
    assert len(f["results"]) == 20
    for z in f["results"]:
        l = z["lane"]
        a = z["arm"]
        s = z["opt"]
        assert z["models"] == {
            k: t["model_hashes"][f"models/{l}/{s}/{m}.bin"]
            for k, m in (("B", "B"), ("Q", a))
        }
        assert (
            sha(RUN / z["raw"]) == z["raw_sha"]
            and sha(RUN / z["stderr"]) == z["stderr_sha"]
        )
        rr = [json.loads(x) for x in (RUN / z["raw"]).open()]
        assert len(rr) == 4
        c = out.setdefault(a, C.Counter())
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
                assert q["best"] == g["history"][g["initial_plies"] + i]
                assert y["network"] == (
                    "Q" if y["player"] == g["candidate_player"] else "B"
                )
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

    f = read(RUN / "x1_leaf141.json")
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
    p = read(RUN / "x1_memory141.json")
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
    w = read(D / "MATHHARNESS141.json")
    p = w["seq141_proposal"]
    before = p["masses"].copy()
    assert not p["events"]
    src = sha(D / "RUN_TEST141.json")
    srcs = sha(D / "RUN_TEST_SMALL141.json")
    vs = sha(D / "VALIDATE141.json")
    event = mean_group(
        {
            l: -z["log_NE_mean"]
            for l, z in s["test"].items()
            if z["event_semantic"] == 2 * z["roots"]
        }
    )
    if event:
        assert credit(p, "matched_event_cost", "N", "E", event, src)
    vblocks = {}
    for sp, source in (("test", src), ("test_small", srcs)):
        # A positive debit reduction is admitted only if the sealed tolerance
        # survives; negative paired degradation penalized separately. Finite proxy.
        b = mean_group(
            {
                l: (
                    -max(0.0, z["v_worst_max"] - 0.1)
                    - max(0.0, z["v_degrade_mean"] - 0.02)
                    if z["v_worst_max"] > 0.1 + 1e-9
                    or z["v_degrade_mean"] > 0.02 + 1e-9
                    else math.log(
                        z["totals"]["B"]["evals"] / max(1, z["totals"]["V"]["evals"])
                    )
                )
                for l, z in s[sp].items()
                if z["stops"]
            }
        )
        if b:
            assert credit(p, "runtime_value_proxy", "V", "B:" + sp, b, source)
        vblocks[sp] = b
    # Same logical cap, real forced samples. Paired child-value difference only,
    # not actual posterior VOI; cost charged as fractional evaluator difference.
    ablocks = mean_group(
        {
            l: -z["a_degrade_mean"]
            - 0.1
            * (z["totals"]["A"]["evals"] - z["totals"]["B"]["evals"])
            / max(1, z["totals"]["B"]["evals"])
            for l, z in s["test"].items()
            if z["forced"]
        }
    )
    if ablocks:
        assert credit(p, "allocation_value_proxy", "A", "B", ablocks, src)
    blocks = {}
    for a in ("A25", "A50", "A100", "W0", "W50vsW0", "D", "DPvsD", "DVvsD"):
        b = mean_group({l: q["gains"][l][a] for l in q["active"][a]})
        if not b:
            continue
        k, ref = a.split("vs") if "vs" in a else (a, "B")
        typ = (
            "weighted_teacher_proxy"
            if a in ("W0", "W50vsW0")
            else "head_ablation_proxy"
            if a in ("DPvsD", "DVvsD")
            else "natural_teacher_proxy"
        )
        assert credit(p, typ, k, ref, b, vs)
        blocks[a] = b
    assert sum(w["bank"].values()) == 16384
    total = sum(
        counts[k]
        for k in (
            "train",
            "calibration",
            "cal_small",
            "test",
            "test_small",
            "neural",
            "arena",
            "arena_native",
            "arena_small",
            "diagnostic",
        )
    )
    out = dict(
        counts=dict(counts),
        generic_receipt_occurrences=total,
        unique_execution_receipts=total - 4 * 23 * 24,
        x1=xx,
        search=s,
        quality=q,
        diagnostic=diag,
        event_blocks=event,
        V_blocks=vblocks,
        A_blocks=ablocks,
        teacher_blocks=blocks,
        weight_before=before,
        weight_after=p["masses"],
        credits=len(p["events"]),
        blocks=sum(e["n"] for e in p["events"]),
        scope="independent serialized facts and OpenSpiel subset; NumPy loss/forward; fresh successor proxy contender set not minimax; deterministic repeated references not independent; 2208 first timing receipts also exported under extra, excluded from unique execution total. Post-selection diagnostic games and selected aliases excluded from credit. Correlated candidate contrasts are not independent statistical evidence.",
    )
    write(D / "AUDIT141.json", out)
    write(D / "MATHHARNESS141.json", w)
    print("AUDIT", total, counts, "X1", xx, flush=True)
    print("EVENT", event, "V", vblocks, "A", ablocks, "TEACHER", blocks, flush=True)
    print("EXACT", q["search_exact"], q["neural_exact"], flush=True)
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
