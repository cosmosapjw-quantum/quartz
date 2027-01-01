from checkpoint119 import *
import experiment119 as ex, tail119 as tail, arena119 as arena
import collections as C, statistics as st, random
import diagnostics119 as diag


def c07():
    assert git("log", "-1", "--format=%s").startswith("research(origin119 C06)")
    fs = [
        D / "PLAN119.json",
        D / "experiment119.py",
        D / "tail119.py",
        D / "math119.py",
        D / "arena119.py",
        D / "coding_end119.py",
        D / "diagnostics119.py",
        ROOT / "src/mcts/adaptive117.rs",
        ROOT / "src/mcts/proof111.rs",
        ROOT / "scripts/p2/p2bench.py",
        ex.NEW,
    ]
    p = read(D / "PLAN119.json")
    for v in p["models"].values():
        assert sha(v["path"]) == v["sha256"]
        fs.append(Path(v["path"]))
    for v in p["panels"].values():
        assert sha(v["path"]) == v["sha256"]
        fs.append(Path(v["path"]))
    write(
        D / "RUNFREEZE119.json",
        dict(
            files={str(f): sha(f) for f in fs},
            scope="fixed policies and binary from C05, no fit; freeze before test",
        ),
    )
    s = tail.run("causaltest")
    w = read(D / "MATHHARNESS119.json")
    w["seq119_proposal"]["test"] = s
    write(D / "MATHHARNESS119.json", w)
    credit(
        "119:test:" + s["source_sha"],
        {
            "G": s["pairs"]["G__X"]["mean"],
            "D": s["pairs"]["D__G"]["mean"],
            "J": s["pairs"]["J__D"]["mean"],
        },
        24,
    )
    f = md(
        "C07.md",
        """Independent 24 depth-stratified roots, five native policies with identical NN prefix, retained frontier and ordered shared-budget scheduler independently replayed; two actual fixed opponent tails averaged per root. Exact interval and query prices, fixed-goal and mixed G/D contrasts, J/D allocation. No new fit or outcome-based changes.""",
    )
    commit(
        "C07",
        "Execute held-out frontier choices and actual terminal utilities",
        [
            f,
            D / "RUNFREEZE119.json",
            D / "SUMMARY_CAUSALTEST119.json",
            D / "arena119.py",
            D / "coding_end119.py",
            D / "diagnostics119.py",
        ],
    )
    print("TEST119", json.dumps(s), flush=True)


def timing():
    import numpy as np, torch

    ex.prepare()
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(ex.NEW)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    arms = ex.ARMS
    roots = read(D / "OPEN_CAUSALTEST119.json")["openings"][:6]
    sides = {a: ex.b.Side(ex.SPECS[a], "X1") for a in arms}
    rows = []
    rng = random.Random(1198)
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
                    ex.prefix(out["P"], z)
                    assert out["P"]["rows"] == z["rows"]
    finally:
        for s in sides.values():
            s.close()
    write(RUN / "TIMING119.json", rows)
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
    write(D / "TIMING119.json", out)
    print("TIMING119", json.dumps(out), flush=True)


def c08():
    for p, h in read(D / "RUNFREEZE119.json")["files"].items():
        assert sha(p) == h
    s = arena.run()
    signals = {}
    for k, v in s.items():
        a, b = k.split("__")
        if (a, b) not in (("G", "X"), ("D", "G"), ("J", "D")):
            continue
        signals[a] = (
            (v["score"] - 0.5)
            + 0.05 * (1 - v["ec_ratio"])
            + 0.05 * (1 - v["cpu_ratio"])
        )
    credit("119:arena:" + sha(D / "SUMMARY_ARENA119.json"), signals, 16)
    transfer = {}
    for name in ("A1_11331", "C3L_11331"):
        transfer[name] = arena.run("transfer", name)
    write(D / "TRANSFER119.json", transfer)
    timing()
    dg = diag.run()
    print("DIAGNOSTICS119", json.dumps(dg), flush=True)
    w = read(D / "MATHHARNESS119.json")
    w["seq119_proposal"]["separate_transfer"] = transfer
    write(D / "MATHHARNESS119.json", w)
    f = md(
        "C08.md",
        """128 actual EXIT1 paired games across16 fresh starts, G/X,D/G,J/D,J/P. 64 additional games on8 transfer starts with two prior scratch evaluators, J/X and J/P. Same-root timing 6 roots x3 reps x5 arms, identical NN/visits, randomized order and excluded warmup. Actual retained slice and regret-bound diagnostics, reference fixed-goal restart cost distinct from wall time. No new training, NI or same realized CPU claim. Core arena credit only; transfer separately preserved.""",
    )
    commit(
        "C08",
        "Execute native arena, evaluator transfer and matched-root timing",
        [
            f,
            D / "SUMMARY_ARENA119.json",
            D / "TRANSFER119.json",
            D / "TIMING119.json",
            D / "DIAGNOSTICS119.json",
            *[D / ("SUMMARY_TRANSFER_" + k + "119.json") for k in transfer],
        ],
    )
    print("ARENA_RESULT119", json.dumps(s), flush=True)
    print("TRANSFER119", json.dumps(transfer), flush=True)


def c09():
    for s in ("causaldev", "causaltest"):
        f = D / ("SUMMARY_" + s.upper() + "119.json")
        h = sha(f)
        tail.summarize(s)
        assert sha(f) == h
    for s, m in (("arena", "X1"), ("transfer", "A1_11331"), ("transfer", "C3L_11331")):
        f = D / (
            "SUMMARY_" + s.upper() + ("_" + m if s == "transfer" else "") + "119.json"
        )
        h = sha(f)
        arena.summarize(s, m)
        assert sha(f) == h
    for p, h in read(D / "RUNFREEZE119.json")["files"].items():
        assert sha(p) == h
    for p, h in read(D / "SOURCE119.json")["inputs"].items():
        assert sha(p) == h
    for p, h in read(D / "HISTORICAL119.json")["sources"].items():
        assert sha(p) == h
    assert git("rev-parse", "research/quartz-origin118-polarity-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE119.json")["p2"]
    )
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin119_target_20261202"),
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
    with (RUN / "THEORY_RECHECK119.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "math119.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK119.json") == read(D / "THEORY_CHECK119.json")
    f = D / "DIAGNOSTICS119.json"
    h = sha(f)
    diag.run()
    assert sha(f) == h
    rows = read(RUN / "TIMING119.json")
    assert len(rows) == 90
    bank = {r["opening_id"]: r for r in read(D / "OPEN_CAUSALTEST119.json")["openings"]}
    for r in rows:
        b = [0] * 49
        for i, m in enumerate(bank[r["root"]]["moves"]):
            b[m] = 1 if i % 2 == 0 else -1
        ex.audit(r["receipt"], r["arm"])
        tail.features(r["receipt"], b, 1)
    ct = C.Counter()
    for v in [
        *read(D / "SUMMARY_ARENA119.json").values(),
        *[v for m in read(D / "TRANSFER119.json").values() for v in m.values()],
    ]:
        ct["games"] += v["games"]
        for z in v["counts"].values():
            ct.update(z)
    assert ct["games"] == 192
    write(
        D / "AUDIT119.json",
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
        """Recompute all root and game summary bytes, independently replay actual goal/interval/slice schedule, legal terminal alternating play and physical NN; validate actual same-root timing and counterfactual fixed-goal repeat query diagnostic. Source hashes and frozen binaries, focused Rust proof/meta/selection regressions and Python exact theory rerun. No external reviewer or full CI/GPU.""",
    )
    commit(
        "C09",
        "Audit actual proof and NN paths and verify regression evidence",
        [f, D / "AUDIT119.json"],
    )
    print("AUDIT119", json.dumps(read(D / "AUDIT119.json")), flush=True)


def c10():
    rows = {
        s: read(D / ("SUMMARY_" + s.upper() + "119.json"))
        for s in ("causaldev", "causaltest", "arena")
    }
    write(
        D / "REPORT119.json",
        dict(
            summaries=rows,
            theory=read(D / "THEORY_CHECK119.json"),
            historical=read(D / "HISTORICAL119.json"),
            transfer=read(D / "TRANSFER119.json"),
            timing=read(D / "TIMING119.json"),
            diagnostics=read(D / "DIAGNOSTICS119.json"),
            audit=read(D / "AUDIT119.json"),
            scope="native retained exact interval proof; exploratory same evaluator and prior scratch transfer; no P2 generalization",
        ),
    )
    f = md(
        "REPORT119.md",
        """# Origin119
Parent """
        + BASE
        + """. Retained exact interval frontier with fixed-goal partition identity, G sign-agnostic and D fixed mixed goals same kernel/cap, J actual incumbent-centered shared proof budget and fallback. Numerical SSOT REPORT119.json. Same NN prefix and upper proof cap, not identical realized CPU. Reference restart work is not measured CPU savings. Only exact collapsed intervals applied to existing root readout. No new training or default promotion, prior P2 unchanged.
""",
    )
    drift = md(
        "DRIFT119.md",
        """Original Git blobs 15f3a198,3bcaa435,7241ad0c re-read and hashes matched. P1: metacontroller retains partial proof evidence and selects a goal/branch, tests actual decision utility rather than pure information; no universal single governing optimum. Experimental slice and cap choices remain. P2 same B5/readout and frozen prior scoped success. P3 working-memory reuse and complementary verification/refutation inspired by FEP/IIT, no literal biology or human signature. P4 actual physical NN, proof work and CPU separate; no cross-path TT, parallel cap or GPU. Native subagent NOT_RUN, serial fallback. No default changes.
""",
    )
    nx = md(
        "NEXT119.md",
        """# Next executable cycle
Read actual REPORT119 and DIAGNOSTICS119. G/D same representation isolates goal masking; J/D additionally changes shared budget and incumbent-centered allocation, not pure resume effect. If G/D alias or J fails strong controls, retain exact interval frontier and query accounting, but do not claim adaptive policy improvement. Next test root-specific proof work allocation based on actual branch-local paid outcomes and decision-bound reduction; share proof evidence across transposition paths only with full state/depth identity and correct monotone propagation. Compare retained vs restarted same goal in actual cost, distinguish local proof from neural refinements. Reuse Origin110 nonmyopic action-value framework when real headroom exists. Strong independent evaluator training and preregistered P2 extension still open; no automatic Origin120.
""",
    )
    commit(
        "C10",
        "Close retained-frontier study and preserve bounded next work",
        [f, D / "REPORT119.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
