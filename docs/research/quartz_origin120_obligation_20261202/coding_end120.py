from checkpoint120 import *
import experiment120 as ex, tail120 as tail, arena120 as arena
import collections as C, statistics as st, random
import diagnostics120 as diag


def c07():
    assert git("log", "-1", "--format=%s").startswith("research(origin120 C06)")
    fs = [
        D / "PLAN120.json",
        D / "experiment120.py",
        D / "tail120.py",
        D / "math120.py",
        D / "arena120.py",
        D / "coding_end120.py",
        D / "diagnostics120.py",
        ROOT / "src/mcts/adaptive117.rs",
        ROOT / "src/mcts/proof111.rs",
        ROOT / "scripts/p2/p2bench.py",
        ex.NEW,
    ]
    p = read(D / "PLAN120.json")
    for v in p["models"].values():
        assert sha(v["path"]) == v["sha256"]
        fs.append(Path(v["path"]))
    for v in p["panels"].values():
        assert sha(v["path"]) == v["sha256"]
        fs.append(Path(v["path"]))
    write(
        D / "RUNFREEZE120.json",
        dict(
            files={str(f): sha(f) for f in fs},
            scope="fixed policies and binary from C05, no fit; freeze before test",
        ),
    )
    s = tail.run("causaltest")
    w = read(D / "MATHHARNESS120.json")
    w["seq120_proposal"]["test"] = s
    write(D / "MATHHARNESS120.json", w)
    credit(
        "120:test:" + s["source_sha"],
        {
            "N": s["pairs"]["N__G"]["mean"],
            "T": s["pairs"]["T__N"]["mean"],
            "A": s["pairs"]["A__J"]["mean"],
        },
        24,
    )
    f = md(
        "C07.md",
        """Independent24 deeper roots, six fixed policies, actual work-directed selection and shared decision-priced scheduler independently replayed including query paths and work pairs. Same NN prefix, two actual fixed tail opponents averaged per root. Compare actual causal terminal utility, not proof count alone. No new fit or outcome-based tuning.""",
    )
    commit(
        "C07",
        "Execute held-out frontier choices and actual terminal utilities",
        [
            f,
            D / "RUNFREEZE120.json",
            D / "SUMMARY_CAUSALTEST120.json",
            D / "arena120.py",
            D / "coding_end120.py",
            D / "diagnostics120.py",
        ],
    )
    print("TEST120", json.dumps(s), flush=True)


def timing():
    import numpy as np, torch

    ex.prepare()
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(ex.NEW)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    arms = ex.ARMS
    roots = read(D / "OPEN_CAUSALTEST120.json")["openings"][:6]
    sides = {a: ex.b.Side(ex.SPECS[a], "X1") for a in arms}
    rows = []
    rng = random.Random(1208)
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
    finally:
        for s in sides.values():
            s.close()
    write(RUN / "TIMING120.json", rows)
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
    write(D / "TIMING120.json", out)
    print("TIMING120", json.dumps(out), flush=True)


def c08():
    for p, h in read(D / "RUNFREEZE120.json")["files"].items():
        assert sha(p) == h
    s = arena.run()
    signals = {}
    for k, v in s.items():
        a, b = k.split("__")
        if (a, b) not in (("N", "G"), ("T", "N"), ("A", "J"), ("A", "X")):
            continue
        z = (
            (v["score"] - 0.5)
            + 0.05 * (1 - v["ec_ratio"])
            + 0.05 * (1 - v["cpu_ratio"])
        )
        signals[a] = min(signals.get(a, z), z)
    credit("120:arena:" + sha(D / "SUMMARY_ARENA120.json"), signals, 16)
    transfer = {}
    for name in ("A1_11331", "C3L_11331"):
        transfer[name] = arena.run("transfer", name)
    write(D / "TRANSFER120.json", transfer)
    timing()
    dg = diag.run()
    print("DIAGNOSTICS120", json.dumps(dg), flush=True)
    w = read(D / "MATHHARNESS120.json")
    w["seq120_proposal"]["separate_transfer"] = transfer
    write(D / "MATHHARNESS120.json", w)
    f = md(
        "C08.md",
        """128 actual EXIT1 paired games across16 starts, N/G,T/N,A/J,A/X, plus64 games on8 separate transfer starts with two frozen prior scratch evaluators, A/X and A/G. Same-root timing6 roots x3 reps x6 arms, physical NN and CPU, actual proof kernel time, goal and branch diagnostics. No new training, NI or equal realized CPU claim. Core arena credit only; transfer separately preserved.""",
    )
    commit(
        "C08",
        "Execute native arena, evaluator transfer and matched-root timing",
        [
            f,
            D / "SUMMARY_ARENA120.json",
            D / "TRANSFER120.json",
            D / "TIMING120.json",
            D / "DIAGNOSTICS120.json",
            *[D / ("SUMMARY_TRANSFER_" + k + "120.json") for k in transfer],
        ],
    )
    print("ARENA_RESULT120", json.dumps(s), flush=True)
    print("TRANSFER120", json.dumps(transfer), flush=True)


def c09():
    for s in ("causaldev", "causaltest"):
        f = D / ("SUMMARY_" + s.upper() + "120.json")
        h = sha(f)
        tail.summarize(s)
        assert sha(f) == h
    for s, m in (("arena", "X1"), ("transfer", "A1_11331"), ("transfer", "C3L_11331")):
        f = D / (
            "SUMMARY_" + s.upper() + ("_" + m if s == "transfer" else "") + "120.json"
        )
        h = sha(f)
        arena.summarize(s, m)
        assert sha(f) == h
    for p, h in read(D / "RUNFREEZE120.json")["files"].items():
        assert sha(p) == h
    for p, h in read(D / "SOURCE120.json")["inputs"].items():
        assert sha(p) == h
    for p, h in read(D / "HISTORICAL120.json")["sources"].items():
        assert sha(p) == h
    assert git("rev-parse", "research/quartz-origin119-frontier-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE120.json")["p2"]
    )
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin120_target_20261202"),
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
    with (RUN / "THEORY_RECHECK120.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "math120.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK120.json") == read(D / "THEORY_CORRECTED120.json")
    f = D / "DIAGNOSTICS120.json"
    h = sha(f)
    diag.run()
    assert sha(f) == h
    rows = read(RUN / "TIMING120.json")
    assert len(rows) == 108
    bank = {r["opening_id"]: r for r in read(D / "OPEN_CAUSALTEST120.json")["openings"]}
    for r in rows:
        b = [0] * 49
        for i, m in enumerate(bank[r["root"]]["moves"]):
            b[m] = 1 if i % 2 == 0 else -1
        ex.audit(r["receipt"], r["arm"])
        tail.features(r["receipt"], b, 1)
    ct = C.Counter()
    for v in [
        *read(D / "SUMMARY_ARENA120.json").values(),
        *[v for m in read(D / "TRANSFER120.json").values() for v in m.values()],
    ]:
        ct["games"] += v["games"]
        for z in v["counts"].values():
            ct.update(z)
    assert ct["games"] == 192
    write(
        D / "AUDIT120.json",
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
        """Recompute all raw summaries and diagnostics byte-identically, independently replay actual goal/interval/work/path/slice schedule and root score, legal alternating terminal play and physical NN. Recheck same-root timing, previous source hashes, frozen binaries, focused Rust regressions and corrected finite theory. No external reviewer/full CI/GPU.""",
    )
    commit(
        "C09",
        "Audit actual proof and NN paths and verify regression evidence",
        [f, D / "AUDIT120.json"],
    )
    print("AUDIT120", json.dumps(read(D / "AUDIT120.json")), flush=True)


def c10():
    rows = {
        s: read(D / ("SUMMARY_" + s.upper() + "120.json"))
        for s in ("causaldev", "causaltest", "arena")
    }
    write(
        D / "REPORT120.json",
        dict(
            summaries=rows,
            theory=read(D / "THEORY_CORRECTED120.json"),
            historical=read(D / "HISTORICAL120.json"),
            transfer=read(D / "TRANSFER120.json"),
            timing=read(D / "TIMING120.json"),
            diagnostics=read(D / "DIAGNOSTICS120.json"),
            audit=read(D / "AUDIT120.json"),
            scope="native constructive goal obligations; exploratory same evaluator and prior scratch transfer; no P2 generalization",
        ),
    )
    f = md(
        "REPORT120.md",
        """# Origin120
Parent """
        + BASE
        + """. Constructive win and loss obligations, exact abstract exposed-leaf min/sum recurrence, native work-directed N/T, decision-priced A. Numerical SSOT REPORT120.json. Work counts and latent endpoint sign probability are scheduling surrogates, not calibrated future oracle success or CPU cost. Actual paired roots and arena decide candidate usefulness, no default promotion. Corrected small-game path diagnostic preserved separately from original R07. No cross-path sharing or new strong evaluator training.
""",
    )
    drift = md(
        "DRIFT120.md",
        """Original Git blobs 15f3a198,3bcaa435,7241ad0c re-read and hashes matched. P1 moves from sign aliases to actual expected readout gain proxy per proof obligation work; actual terminal utility measured, no calibrated VOC or universal single principle established. P2 frozen scoped success and common B5/readout. P3 GM-like complementary verify/refute and proof memory, FEP risk/cost and IIT constraint integration as operational hypotheses only. P4 physical NN and proof queries, measured CPU, no hard CPU/parallel claim. Experimental slice/cap/price explicit; global bank preserved, historical alias not double credited. Native subagent NOT_RUN, serial fallback.
""",
    )
    nx = md(
        "NEXT120.md",
        """# Next cycle
Read actual REPORT120 and DIAGNOSTICS120. Separate exact work recurrence, real distinct path behavior, certificate yield, terminal utility and CPU. If A loses to strong fixed controls, preserve directional obligations but replace latent sign probability with actual conditional proof success and cost labels from paid slices; do not tune on frozen test. Consider a cheap transposition leaf-oracle cache with exact ordered masks and frozen procedure identity; tree proof counts must not be interpreted as DAG proof-size minima. Compare same logical query path and physical oracle work with/without reuse, then dynamic allocation at matched actual resources. Strong N1 independent adequately trained models and preregistered P2 extension remain open. No automatic Origin121.
""",
    )
    commit(
        "C10",
        "Close constructive-obligation study and preserve bounded next work",
        [f, D / "REPORT120.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
