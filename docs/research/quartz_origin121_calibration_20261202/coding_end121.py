from checkpoint121 import *
import experiment121 as ex, tail121 as tail, arena121 as arena
import collections as C, statistics as st, random
import diagnostics121 as diag


def c07():
    assert git("log", "-1", "--format=%s").startswith("research(origin121 C06)")
    fs = [
        D / "PLAN121.json",
        D / "experiment121.py",
        D / "tail121.py",
        D / "math121.py",
        D / "arena121.py",
        D / "coding_end121.py",
        D / "diagnostics121.py",
        D / "MODEL121.json",
        D / "calibrate121.py",
        ROOT / "src/mcts/calibration121_table.rs",
        ROOT / "src/mcts/adaptive117.rs",
        ROOT / "src/mcts/proof111.rs",
        ROOT / "scripts/p2/p2bench.py",
        ex.NEW,
    ]
    p = read(D / "PLAN121.json")
    for v in p["models"].values():
        assert sha(v["path"]) == v["sha256"]
        fs.append(Path(v["path"]))
    for v in p["panels"].values():
        assert sha(v["path"]) == v["sha256"]
        fs.append(Path(v["path"]))
    write(
        D / "RUNFREEZE121.json",
        dict(
            files={str(f): sha(f) for f in fs},
            scope="fixed model R07 and policies/binary C05; freeze before test",
        ),
    )
    s = tail.run("causaltest")
    w = read(D / "MATHHARNESS121.json")
    w["seq121_proposal"]["test"] = s
    write(D / "MATHHARNESS121.json", w)
    credit("121:test:" + s["source_sha"], {"C": s["pairs"]["C__T"]["mean"]}, 24)
    f = md(
        "C07.md",
        """Independent24 deeper roots, six policies, same B5 NN prefix, actual two-opponent terminal continuations, exact cache parity and independent empirical scheduler and physical oracle accounting. Frozen historical model, no new fit/tuning. C vs T utility credit; cache logical aliases not double credited.""",
    )
    commit(
        "C07",
        "Execute held-out frontier choices and actual terminal utilities",
        [
            f,
            D / "RUNFREEZE121.json",
            D / "SUMMARY_CAUSALTEST121.json",
            D / "arena121.py",
            D / "coding_end121.py",
            D / "diagnostics121.py",
        ],
    )
    print("TEST121", json.dumps(s), flush=True)


def timing():
    import numpy as np, torch

    ex.prepare()
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(ex.NEW)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    arms = ex.ARMS
    roots = read(D / "OPEN_CAUSALTEST121.json")["openings"][:6]
    sides = {a: ex.b.Side(ex.SPECS[a], "X1") for a in arms}
    rows = []
    rng = random.Random(1218)
    try:
        for q in roots:
            b = np.zeros(49, dtype=np.int8)
            for i, m in enumerate(q["moves"]):
                b[m] = 1 if i % 2 == 0 else -1
            for a, s in sides.items():
                s.move(b, 1)
            for rep in range(3):
                names = list(arms)
                rng.shuffle(names)
                out = {}
                for a in names:
                    z = sides[a].move(b, 1)
                    ex.audit(z, a)
                    tail.features(z, b, 1)
                    out[a] = z
                    rows.append(dict(root=q["opening_id"], rep=rep, arm=a, receipt=z))
                for z in out.values():
                    ex.prefix(out["X"], z)
                    assert out["X"]["rows"] == z["rows"]
                ex.parity(out["T"], out["K"])
                ex.parity(out["C"], out["H"])
    finally:
        for s in sides.values():
            s.close()
    write(RUN / "TIMING121.json", rows)
    out = {}
    for a in arms:
        zs = [r["receipt"] for r in rows if r["arm"] == a]
        ps = [p for z in zs for p in (ex.decision(z) or {}).get("proofs", [])]
        out[a] = dict(
            n=len(zs),
            nn=sum(z["rows"] for z in zs),
            cpu_sum_ms=sum(z["srv_cpu_ms"] + z["py_cpu_ms"] for z in zs),
            wall_sum_ms=sum(z["wall_ms"] for z in zs),
            cpu_median_ms=st.median(z["srv_cpu_ms"] + z["py_cpu_ms"] for z in zs),
            proof_ms=sum(p["elapsed_ns"] / 1e6 for p in ps),
            queries=sum(p["work"]["queries"] for p in ps),
            cache_hits=sum(p["work"].get("cache_hits121", 0) for p in ps),
            physical_queries=sum(
                p["work"]["queries"] - p["work"].get("cache_hits121", 0) for p in ps
            ),
            window_work=sum(
                sum(
                    p["work"].get(k, 0)
                    for k in (
                        "terminal_window_visits",
                        "classification_window_visits",
                        "e5_window_visits",
                    )
                )
                for p in ps
            ),
        )
    write(D / "TIMING121.json", out)
    print("TIMING121", json.dumps(out), flush=True)


def c08():
    for p, h in read(D / "RUNFREEZE121.json")["files"].items():
        assert sha(p) == h
    s = arena.run()
    signals = {}
    for k, v in s.items():
        a, b = k.split("__")
        if a != "C":
            continue
        z = (
            (v["score"] - 0.5)
            + 0.05 * (1 - v["ec_ratio"])
            + 0.05 * (1 - v["cpu_ratio"])
        )
        signals[a] = min(signals.get(a, z), z)
    credit("121:arena:" + sha(D / "SUMMARY_ARENA121.json"), signals, 16)
    transfer = {}
    for name in ("A1_11331", "C3L_11331"):
        transfer[name] = arena.run("transfer", name)
    write(D / "TRANSFER121.json", transfer)
    timing()
    dg = diag.run()
    print("DIAGNOSTICS121", json.dumps(dg), flush=True)
    t = read(D / "TIMING121.json")
    credit(
        "121:cache:" + sha(D / "TIMING121.json"),
        {
            a: 0.05 * (1 - t[a]["proof_ms"] / t[b]["proof_ms"])
            for a, b in (("K", "T"), ("H", "C"))
            if t[b]["proof_ms"] > 0
        },
        6,
    )
    w = read(D / "MATHHARNESS121.json")
    w["seq121_proposal"]["separate_transfer"] = transfer
    write(D / "MATHHARNESS121.json", w)
    f = md(
        "C08.md",
        """128 actual EXIT1 paired games on16 fresh starts, K/T,C/A,C/T,H/C; 64 games on8 transfer starts with prior two scratch models, C/T and C/A. Same-root timing6 roots x3 reps x6 policies; exact cache parity, logical/physical query distinction and actual CPU. Prospective selected-slice prediction diagnostics on A and C separately. Credit C weakest core direct contrast, cache measured proof kernel timing separately (small noisy descriptive signal). No new evaluator training or NI.""",
    )
    commit(
        "C08",
        "Execute native arena, evaluator transfer and matched-root timing",
        [
            f,
            D / "SUMMARY_ARENA121.json",
            D / "TRANSFER121.json",
            D / "TIMING121.json",
            D / "DIAGNOSTICS121.json",
            *[D / ("SUMMARY_TRANSFER_" + k + "121.json") for k in transfer],
        ],
    )
    print("ARENA_RESULT121", json.dumps(s), flush=True)
    print("TRANSFER121", json.dumps(transfer), flush=True)


def c09():
    for s in ("causaldev", "causaltest"):
        f = D / ("SUMMARY_" + s.upper() + "121.json")
        h = sha(f)
        tail.summarize(s)
        assert sha(f) == h
    for s, m in (("arena", "X1"), ("transfer", "A1_11331"), ("transfer", "C3L_11331")):
        f = D / (
            "SUMMARY_" + s.upper() + ("_" + m if s == "transfer" else "") + "121.json"
        )
        h = sha(f)
        arena.summarize(s, m)
        assert sha(f) == h
    for p, h in read(D / "RUNFREEZE121.json")["files"].items():
        assert sha(p) == h
    for p, h in read(D / "SOURCE121.json")["inputs"].items():
        assert sha(p) == h
    for p, h in read(D / "HISTORICAL121.json")["sources"].items():
        assert sha(p) == h
    import calibrate121 as cal

    m = read(D / "MODEL121.json")
    tr, te, ct, src = cal.load_history()
    assert src == m["sources"] and ct == m["training_counts"]
    assert tr == read(RUN / "TRAIN121.json") and te == read(RUN / "HISTTEST121.json")
    assert (
        cal.fit(tr)["table"] == m["table"]
        and cal.diagnostics(te, m) == m["retrospective_test"]
    )
    assert git("rev-parse", "research/quartz-origin120-obligation-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE121.json")["p2"]
    )
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin121_target_20261202"),
        CARGO_PROFILE_RELEASE_LTO="thin",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_BUILD_JOBS="4",
    )
    tests = {}
    for name, pat in (
        ("PROOF", "mcts::proof111::tests"),
        ("ADAPT117", "mcts::adaptive117::tests"),
        ("ADAPT116", "mcts::adaptive116::tests"),
        ("CAUSAL", "mcts::causal115::tests"),
        ("REINVEST", "mcts::reinvest114::tests"),
        ("META", "mcts::meta::tests"),
        ("SELECT", "mcts::select::tests"),
    ):
        log = RUN / ("REG_" + name + ".log")
        with log.open("w") as o:
            r = subprocess.run(
                [
                    "cargo",
                    "test",
                    "--release",
                    "--bin",
                    "mcts_demo",
                    pat,
                    "--",
                    "--test-threads=2",
                ],
                cwd=ROOT,
                env=e,
                stdout=o,
                stderr=subprocess.STDOUT,
            )
        assert r.returncode == 0, log.read_text()[-3000:]
        tests[name] = [l for l in log.read_text().splitlines() if "test result:" in l][
            -1
        ]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "py_compile",
            *[str(f) for f in D.glob("*.py")],
            str(ROOT / "scripts/p2/p2bench.py"),
        ],
        check=True,
    )
    with (RUN / "THEORY_RECHECK121.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "math121.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK121.json") == read(D / "THEORY_CHECK121.json")
    f = D / "DIAGNOSTICS121.json"
    h = sha(f)
    diag.run()
    assert sha(f) == h
    rows = read(RUN / "TIMING121.json")
    assert len(rows) == 108
    bank = {r["opening_id"]: r for r in read(D / "OPEN_CAUSALTEST121.json")["openings"]}
    for r in rows:
        b = [0] * 49
        for i, m in enumerate(bank[r["root"]]["moves"]):
            b[m] = 1 if i % 2 == 0 else -1
        ex.audit(r["receipt"], r["arm"])
        tail.features(r["receipt"], b, 1)
    ct = C.Counter()
    for v in [
        *read(D / "SUMMARY_ARENA121.json").values(),
        *[v for m in read(D / "TRANSFER121.json").values() for v in m.values()],
    ]:
        ct["games"] += v["games"]
        for z in v["counts"].values():
            ct.update(z)
    assert ct["games"] == 192
    write(
        D / "AUDIT121.json",
        dict(
            arena_and_transfer=dict(ct),
            causal={
                s: tail.verify(tail.load(s), s) for s in ("causaldev", "causaltest")
            },
            timing_requests=len(rows),
            rust_tests=tests,
            theory_rechecked=True,
            source_unchanged=True,
            python_compile=True,
            scope="orthogonal reference and raw replay, no full CI/native subagent",
        ),
    )
    f = md(
        "C09.md",
        """Recompute actual causal and arena summaries and diagnostics byte-identically. Independent proof work/path/cache and probability/score replay, strict legal alternating terminal play and NN costs, fixed logical parity. Recompute historical training table and test metrics, input/binary hashes, focused Rust regression and finite exact theory. No full CI, GPU or external reviewer.""",
    )
    commit(
        "C09",
        "Audit actual proof and NN paths and verify regression evidence",
        [f, D / "AUDIT121.json"],
    )
    print("AUDIT121", json.dumps(read(D / "AUDIT121.json")), flush=True)


def c10():
    rows = {
        s: read(D / ("SUMMARY_" + s.upper() + "121.json"))
        for s in ("causaldev", "causaltest", "arena")
    }
    write(
        D / "REPORT121.json",
        dict(
            summaries=rows,
            theory=read(D / "THEORY_CHECK121.json"),
            historical=read(D / "HISTORICAL121.json"),
            transfer=read(D / "TRANSFER121.json"),
            timing=read(D / "TIMING121.json"),
            diagnostics=read(D / "DIAGNOSTICS121.json"),
            audit=read(D / "AUDIT121.json"),
            scope="native empirical certificate model and exact oracle cache; exploratory same evaluator and prior scratch transfer; no P2 generalization",
        ),
    )
    f = md(
        "REPORT121.md",
        """# Origin121
Parent """
        + BASE
        + """. Conditional actual certificate outcome distribution and query-cost model learned from prior A120 slices, native C/H decision-price actions, exact request-local leaf cache K/H, frozen T/X/A controls. REPORT121.json numerical SSOT. Probability prediction evaluated on selected actions only, not causal probabilities for unseen alternatives. Fixed logical cap enables exact cache semantic parity; physical misses separate, no DAG merging. No default promotion, new training or P2 extension. Initial path substitution and Rust float literal failures preserved and repaired.
""",
    )
    drift = md(
        "DRIFT121.md",
        """Original Git blobs 15f3a198,3bcaa435,7241ad0c re-read and hashes matched. P1 actual bounded proof-success and cost model separate from latent game value; active computation choice still surrogate decision gain, not universal principle. P2 same B5 and readout, frozen prior scoped result. P3 epistemic vs decision uncertainty and working-memory reuse as operational FEP/IIT-inspired constructs, no literal biology/human GM signature. P4 logical query and physical oracle work plus CPU, no hard CPU or parallel claim. Historical data grouping and frozen fit preserve provenance. Native subagent NOT_RUN, serial fallback. No default change.
""",
    )
    nx = md(
        "NEXT121.md",
        """# Next cycle
Use REPORT121 and DIAGNOSTICS121. If conditional success prediction improves but C fails strongest T/X, distinguish rare event prediction from decision value and off-policy acquisition. Preserve feasible masks, actual certificate and cost labels, avoid repeated threshold sweeps. Construct a randomized or exhaustive small action panel at identical retained frontier states (not only chosen A/C actions), collect actual alternative proof work and continuation outcomes, test robust lower-cost STOP vs proof/NN choice, reuse Origin110 nonmyopic value with actual transition labels. If request-local cache hit rate is negligible, do not promote; test broader reuse only with exact state/procedure identity and measured hit benefit, not unproved DAG counts. Strong new evaluator training and scoped prereg NI remain separate. No automatic Origin122.
""",
    )
    commit(
        "C10",
        "Close empirical certificate and cache study and preserve bounded next work",
        [f, D / "REPORT121.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
