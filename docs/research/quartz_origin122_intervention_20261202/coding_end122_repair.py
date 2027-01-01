from checkpoint122 import *
import experiment122 as ex, panel122 as p, learn122 as learn, arena122 as arena, diagnostics122 as diag
import collections as C, statistics as st, random


def c07():
    assert git("log", "-1", "--format=%s").startswith("research(origin122 C06)")
    files = [
        D / x
        for x in (
            "PLAN122.json",
            "experiment122.py",
            "panel122.py",
            "math122.py",
            "arena122.py",
            "coding_end122.py",
            "diagnostics122.py",
            "learn122.py",
            "MODEL122.json",
        )
    ]
    files += [
        ROOT / x
        for x in (
            "src/mcts/intervention122_table.rs",
            "src/mcts/adaptive117.rs",
            "src/mcts/mod.rs",
            "scripts/p2/p2bench.py",
        )
    ]
    files += [ex.NEW, RUN / "mcts_demo122_panel"]
    plan = read(D / "PLAN122.json")
    for v in [*plan["models"].values(), *plan["panels"].values()]:
        assert sha(v["path"]) == v["sha256"]
        files.append(Path(v["path"]))
    write(
        D / "RUNFREEZE122.json",
        dict(
            files={str(f): sha(f) for f in files},
            scope="fixed learned table and final binary from C06 committed before any heldout outcomes",
        ),
    )
    s = p.run("causaltest", ex.NEW, ex.ARMS)
    credit(
        "122:test:" + s["source_sha"],
        {a: min(s["pairs"][a + "__" + b]["mean"] for b in "STX") for a in "EG"},
        24,
    )
    w = read(D / "MATHHARNESS122.json")
    w["seq122_proposal"]["test"] = s
    write(D / "MATHHARNESS122.json", w)
    f = md(
        "C07.md",
        """Independent24 roots, actual all eight fixed and two learned native policies with shared prefix; exact E/G selected macro parity, R/F/D common first slice and retained F, full paired continuation. No refit or changes to runtime after data. E/G credit weakest strong contrast S/T/X; actual fixed root labels not selected-slice extrapolation.""",
    )
    commit(
        "C07",
        "Execute independent full-intervention and learned native test",
        [
            f,
            D / "RUNFREEZE122.json",
            D / "SUMMARY_CAUSALTEST122.json",
            D / "arena122.py",
            D / "coding_end122.py",
            D / "diagnostics122.py",
        ],
    )
    print("TEST122", json.dumps(s), flush=True)


def timing():
    import numpy as np, torch

    ex.prepare()
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(ex.NEW)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    names = ex.ARMS
    roots = read(D / "OPEN_CAUSALTEST122.json")["openings"][:6]
    sides = {a: ex.b.Side(ex.SPECS[a], "X1") for a in names}
    rows = []
    rng = random.Random(1228)
    try:
        for q in roots:
            b = np.zeros(49, dtype=np.int8)
            for i, m in enumerate(q["moves"]):
                b[m] = 1 if i % 2 == 0 else -1
            for a, s in sides.items():
                s.move(b, 1)
            for rep in range(3):
                order = list(names)
                rng.shuffle(order)
                out = {}
                for a in order:
                    z = sides[a].move(b, 1)
                    ex.audit(z, a)
                    p.features(z, b, 1, a)
                    out[a] = z
                    rows.append(dict(root=q["opening_id"], rep=rep, arm=a, receipt=z))
                p.common(dict(opening=q, arms=out), names)
    finally:
        for s in sides.values():
            s.close()
    write(RUN / "TIMING122.json", rows)
    out = {}
    for a in names:
        zs = [r["receipt"] for r in rows if r["arm"] == a]
        ps = [q for z in zs for q in (ex.decision(z) or {}).get("proofs", [])]
        out[a] = dict(
            n=len(zs),
            nn=sum(z["rows"] for z in zs),
            cpu_sum_ms=sum(z["srv_cpu_ms"] + z["py_cpu_ms"] for z in zs),
            wall_sum_ms=sum(z["wall_ms"] for z in zs),
            cpu_median_ms=st.median(z["srv_cpu_ms"] + z["py_cpu_ms"] for z in zs),
            proof_ms=sum(q["elapsed_ns"] / 1e6 for q in ps),
            queries=sum(q["work"]["queries"] for q in ps),
        )
    write(D / "TIMING122.json", out)
    print("TIMING122", json.dumps(out), flush=True)


def c08():
    for f, h in read(D / "RUNFREEZE122.json")["files"].items():
        assert sha(f) == h
    s = arena.run()
    signals = {}
    for k, v in s.items():
        a, b = k.split("__")
        z = (
            (v["score"] - 0.5)
            + 0.05 * (1 - v["ec_ratio"])
            + 0.05 * (1 - v["cpu_ratio"])
        )
        signals[a] = min(signals.get(a, z), z)
    credit("122:arena:" + sha(D / "SUMMARY_ARENA122.json"), signals, 16)
    transfer = {name: arena.run("transfer", name) for name in ("A1_11331", "C3L_11331")}
    write(D / "TRANSFER122.json", transfer)
    timing()
    dg = diag.run()
    print("DIAGNOSTICS122", json.dumps(dg), flush=True)
    w = read(D / "MATHHARNESS122.json")
    w["seq122_proposal"]["separate_transfer"] = transfer
    write(D / "MATHHARNESS122.json", w)
    f = md(
        "C08.md",
        """128 actual EXIT1 paired games E/G vs T/X and64 prior scratch transfer games E vs T/X. Same-root timing6x3x10 requests with actual CPU/NN/proof, excluded warmups. Exact complete-label conditional IPW/AIPW known uniform logger variance, actual full-panel policy distortion and MI, fixed recipe complementarity. No fitted changes. Core arena credit only; separate transfer not pooled.""",
    )
    commit(
        "C08",
        "Measure direct arena, transfer, cost, and book-derived diagnostics",
        [
            f,
            D / "SUMMARY_ARENA122.json",
            D / "TRANSFER122.json",
            D / "TIMING122.json",
            D / "DIAGNOSTICS122.json",
            *[D / ("SUMMARY_TRANSFER_" + k + "122.json") for k in transfer],
        ],
    )
    print("ARENA_RESULT122", json.dumps(s), flush=True)
    print("TRANSFER122", json.dumps(transfer), flush=True)


def c09():
    for split in ("causaldev", "causaltest"):
        f = D / ("SUMMARY_" + split.upper() + "122.json")
        h = sha(f)
        p.summarize(split)
        assert sha(f) == h
    for split, m in (
        ("arena", "X1"),
        ("transfer", "A1_11331"),
        ("transfer", "C3L_11331"),
    ):
        f = D / (
            "SUMMARY_"
            + split.upper()
            + ("_" + m if split == "transfer" else "")
            + "122.json"
        )
        h = sha(f)
        arena.summarize(split, m)
        assert sha(f) == h
    for f, h in read(D / "RUNFREEZE122.json")["files"].items():
        assert sha(f) == h
    for f, h in read(D / "SOURCE122.json")["inputs"].items():
        assert sha(f) == h
    for f, h in read(D / "HISTORICAL122.json")["sources"].items():
        assert sha(f) == h
    m = learn.fit(p.load("causaldev"))
    assert json.loads(json.dumps(m)) == read(D / "MODEL122.json")
    assert learn.table(m) == (ROOT / "src/mcts/intervention122_table.rs").read_text()
    assert git("rev-parse", "research/quartz-origin121-calibration-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE122.json")["p2"]
    )
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin122_target_20261202"),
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
    with (RUN / "THEORY_RECHECK122.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "math122.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK122.json") == read(D / "THEORY_CHECK122.json")
    f = D / "DIAGNOSTICS122.json"
    h = sha(f)
    diag.run()
    assert sha(f) == h
    rows = read(RUN / "TIMING122.json")
    assert len(rows) == 180
    bank = {r["opening_id"]: r for r in read(D / "OPEN_CAUSALTEST122.json")["openings"]}
    for r in rows:
        b = [0] * 49
        for i, m in enumerate(bank[r["root"]]["moves"]):
            b[m] = 1 if i % 2 == 0 else -1
        ex.audit(r["receipt"], r["arm"])
        p.features(r["receipt"], b, 1, r["arm"])
    ct = C.Counter()
    for v in [
        *read(D / "SUMMARY_ARENA122.json").values(),
        *[v for m in read(D / "TRANSFER122.json").values() for v in m.values()],
    ]:
        ct["games"] += v["games"]
        for z in v["counts"].values():
            ct.update(z)
    assert ct["games"] == 192
    write(
        D / "AUDIT122.json",
        dict(
            arena_and_transfer=dict(ct),
            causal={s: p.verify(p.load(s), s) for s in ("causaldev", "causaltest")},
            timing_requests=len(rows),
            rust_tests=tests,
            theory_rechecked=True,
            model_rechecked=True,
            source_unchanged=True,
            python_compile=True,
            scope="independent Python replay plus focused Rust tests; no full CI/native subagent",
        ),
    )
    f = md(
        "C09.md",
        """Recompute actual complete panels and paired games, replay prefix, proof paths, shared initial R8, actual model choice and exact readout, legal alternating terminal game/cost; exact full-panel DR identities, finite math and fit/table equality; source/binary hashes and focused Rust regression. Gibbs field log_partition is tau log Z in utility units, not bare log Z. Initial C09 compared integer dictionary keys to JSON string keys; normalized JSON comparison corrects representation only. Frozen model and generated Rust table identical; original RUNFREEZE and script preserved. Failure log backed up. No full CI/GPU/external reviewer.""",
    )
    commit(
        "C09",
        "Audit actual alternative paths and regenerate book-derived model",
        [f, D / "AUDIT122.json", D / "coding_end122_repair.py"],
    )
    print("AUDIT122", json.dumps(read(D / "AUDIT122.json")), flush=True)


def c10():
    rows = {
        s: read(D / ("SUMMARY_" + s.upper() + "122.json"))
        for s in ("causaldev", "causaltest", "arena")
    }
    write(
        D / "REPORT122.json",
        dict(
            summaries=rows,
            theory=read(D / "THEORY_CHECK122.json"),
            historical=read(D / "HISTORICAL122.json"),
            transfer=read(D / "TRANSFER122.json"),
            timing=read(D / "TIMING122.json"),
            diagnostics=read(D / "DIAGNOSTICS122.json"),
            audit=read(D / "AUDIT122.json"),
            model=read(D / "MODEL122.json"),
            books=read(D / "BOOKS122.json"),
            scope="complete actual macro intervention and frozen EWM/Gibbs native policy; finite exploratory scope, no P2 generalization",
        ),
    )
    f = md(
        "REPORT122.md",
        """# Origin122
Parent """
        + BASE
        + """. Actual complete macro intervention panels at deterministic replayed common MCTS prefix, retained first R8 and continued F, V and D alternate proof, L resident NN continuation, old X/T. E empirical-welfare maximizer and G Gibbs mixture over120 finite policies, actual board-hash reproducible draw. Complete labels allow exact finite panel utility, known-propensity AIPW diagnostic uses hypothetical random masking with frozen training nuisance. No latent certificate proxy fit, no population/optimal dynamic policy claim. REPORT122.json numerical SSOT. Books cited by exact edition/hash/pages in BOOKS122.json; PDFs not redistributed. No default change.
""",
    )
    drift = md(
        "DRIFT122.md",
        """Original Git blobs 15f3a198,3bcaa435,7241ad0c re-read and hashes matched. P1 target measured decision utility, actual alternate computations with STOP and resident NN; compressed finite policy class, no universal optimum. P2 strong X/T comparison and prior scoped P2 frozen. P3 GM-like metacognitive controller, sequential proof retention and rival inspection, risk/work FEP-inspired and complementary calculation IIT-inspired without literal biological Phi or GM signature. P4 actual physical NN rows, logical proof queries and CPU; hard visit limit not equal realized CPU. Gibbs variational derivation uses supplied Polyanskiy-Wu and empirical welfare uses supplied Wager. Native agents NOT_RUN serial fallback. No new strong evaluator training or default promotion.
""",
    )
    nx = md(
        "NEXT122.md",
        """# Next cycle
Read REPORT122 and DIAGNOSTICS122, especially observed STOP vs expensive macros, F/R and D/R actual headroom, class headroom and E/G transfer. If shallow policy fails, do not tune on frozen test: test richer decision-relevant state only if measured complete-panel heterogeneity supports it; use true retained-frontier alternative transitions after identical R8, cost-aware Bellman over reachable information states and known-propensity logging where full panel too expensive. AIPW compare only with overlap and grouped honest nuisance, not selected old deterministic logs. Study rate-distortion as actual regret under lossy controller representation, not Shannon entropy alone. Preserve strong controls and original P2; prioritize independent adequately trained evaluators/preregistered NI and avoid cache with negligible hit. No automatic Origin123.
""",
    )
    commit(
        "C10",
        "Close complete intervention and book-derived policy study",
        [f, D / "REPORT122.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
