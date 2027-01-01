from checkpoint127 import *
import experiment127 as ex, runner127 as r, diagnostic127 as diag
import collections as C


def signal(v):
    return (
        v["score"]
        - 0.5
        + 0.05 * (1 - v["physical_ratio"])
        + 0.05 * (1 - v["cpu_ratio"])
    )


def c07():
    assert git("log", "-1", "--format=%s").startswith("research(origin127 C06)")
    p = read(D / "PLAN127.json")
    fs = [
        D / x
        for x in (
            "PLAN127.json",
            "experiment127.py",
            "math127.py",
            "runner127.py",
            "coding_end127.py",
            "diagnostic127.py",
        )
    ]
    fs += [
        ROOT / x
        for x in (
            "src/game.rs",
            "src/games/gomoku.rs",
            "src/mcts/identity127.rs",
            "src/mcts/tt.rs",
            "src/mcts/expand.rs",
            "src/mcts/select.rs",
            "src/mcts/mod.rs",
            "src/mcts_server.rs",
        )
    ] + [ex.NEW]
    for v in [*p["models"].values(), *p["panels"].values()]:
        assert sha(v["path"]) == v["sha256"]
        fs.append(Path(v["path"]))
    write(
        D / "RUNFREEZE127.json",
        dict(
            files={str(f): sha(f) for f in fs},
            scope="fixed native identity variants and opening families before independent arena",
        ),
    )
    s = r.run("arena")
    sig = {
        a: signal(s[a + "__" + b])
        for a, b in (("H", "W"), ("S", "W"), ("J", "H"), ("K", "J"), ("Q", "J"))
    }
    # Q/S is a history representation comparison under strict identity; keep separate
    # from the canonical-order mutation Q/J and avoid duplicate credit.
    credit("127:arena:" + sha(D / "SUMMARY_ARENA_X1127.json"), sig, 10)
    w = read(D / "MATHHARNESS127.json")
    w["seq127_proposal"]["arena"] = s
    write(D / "MATHHARNESS127.json", w)
    f = md(
        "C07.md",
        """120 independent actual paired games, same evaluator. H/W history plus replay ordering; S/W and J/H typed graph intervention; K/J exact leaf quotient; Q/J canonical-order intervention; Q/S history under strict TT with canonical root order. Full tensor and actual TT receipts, cost/strength separate, no NI. Q/S not duplicate Q credit.""",
    )
    commit(
        "C07",
        "Validate independent typed TT and history contrasts",
        [
            f,
            D / "RUNFREEZE127.json",
            D / "SUMMARY_ARENA_X1127.json",
            D / "coding_end127.py",
            D / "diagnostic127.py",
        ],
    )
    print("ARENA127", json.dumps(s), flush=True)


def c08():
    for f, h in read(D / "RUNFREEZE127.json")["files"].items():
        assert sha(f) == h
    transfer = {m: r.run("transfer", m) for m in ("A1_11331", "C3L_11331")}
    write(D / "TRANSFER127.json", transfer)
    high = diag.high()
    default = diag.default()
    w = read(D / "MATHHARNESS127.json")
    w["seq127_proposal"]["separate_transfer"] = transfer
    w["seq127_proposal"]["high"] = high
    write(D / "MATHHARNESS127.json", w)
    f = md(
        "C08.md",
        """48 actual transfer games on two frozen prior scratch evaluators; separate 6 paired FIX128 root diagnostic (12 actual requests) and 3 old/new default roots. Inspect actual selected expanded unresolved aliases distinct from materialized exact aliases. No duplicate evidence credit across transfer regimes, no claim adequate new evaluator or GPU speed.""",
    )
    commit(
        "C08",
        "Measure actual high-budget identity risks and evaluator transfer",
        [
            f,
            D / "TRANSFER127.json",
            D / "HIGH_SUMMARY127.json",
            D / "DEFAULT_SUMMARY127.json",
            D / "SUMMARY_TRANSFER_A1_11331127.json",
            D / "SUMMARY_TRANSFER_C3L_11331127.json",
        ],
    )
    print("HIGH127", json.dumps(high), flush=True)
    print("DEFAULT127", json.dumps(default), flush=True)
    print("TRANSFER127", json.dumps(transfer), flush=True)


def c09():
    for split, model in (
        ("dev", "X1"),
        ("arena", "X1"),
        ("transfer", "A1_11331"),
        ("transfer", "C3L_11331"),
    ):
        f = D / ("SUMMARY_" + split.upper() + "_" + model + "127.json")
        h = sha(f)
        r.summarize(split, model)
        assert sha(f) == h
    for name, fn in (
        ("HIGH_SUMMARY127.json", diag.audit_high),
        ("DEFAULT_SUMMARY127.json", diag.audit_default),
    ):
        f = D / name
        h = sha(f)
        fn()
        assert sha(f) == h
    for f, h in read(D / "RUNFREEZE127.json")["files"].items():
        assert sha(f) == h
    for f, h in read(D / "SOURCE127.json")["inputs"].items():
        q = Path(f)
        if q.is_relative_to(ROOT):
            assert (
                hashlib.sha256(
                    subprocess.check_output(
                        ["git", "show", BASE + ":" + str(q.relative_to(ROOT))], cwd=ROOT
                    )
                ).hexdigest()
                == h
            )
        else:
            assert sha(q) == h
    for f, h in read(D / "HISTORICAL127.json")["sources"].items():
        assert sha(f) == h
    assert git("rev-parse", "research/quartz-origin126-history-memory-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE127.json")["p2"]
    )
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin127_target_20261202"),
        CARGO_PROFILE_RELEASE_LTO="thin",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_BUILD_JOBS="4",
    )
    tests = {}
    for name, pat in (
        ("IDENTITY", "typed_identity127"),
        ("TT", "mcts::tt::tests"),
        ("HISTORY", "history126"),
        ("GOMOKU", "games::gomoku::tests"),
        ("PREFIX", "mcts::prefix125::tests"),
        ("PROOF", "mcts::proof111::tests"),
        ("META", "mcts::meta::tests"),
        ("SELECT", "mcts::select::tests"),
    ):
        log = RUN / ("REG_" + name + ".log")
        with log.open("w") as o:
            rr = subprocess.run(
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
        assert rr.returncode == 0, log.read_text()[-3000:]
        tests[name] = [l for l in log.read_text().splitlines() if "test result:" in l][
            -1
        ]
    subprocess.run(
        [sys.executable, "-m", "py_compile", *[str(f) for f in D.glob("*.py")]],
        check=True,
    )
    with (RUN / "THEORY_RECHECK127.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "math127.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK127.json") == read(D / "THEORY_CHECK127.json")
    ct = C.Counter()
    matched = C.Counter()
    for f in D.glob("SUMMARY_*127.json"):
        for v in read(f).values():
            ct["games"] += v["games"]
            matched.update(v["matched"])
            for z in v["counts"].values():
                ct.update(z)
    assert ct["games"] == 200
    write(
        D / "AUDIT127.json",
        dict(
            total=dict(ct),
            matched=dict(matched),
            rust_tests=tests,
            python_compile=True,
            theory_rechecked=True,
            source_unchanged=True,
            scope="independent actual raw input and selected identity membership; native pointer audit and exact finite key tests; no full CI/GPU or native reviewer",
        ),
    )
    f = md(
        "C09.md",
        """Regenerate all actual game and high/default summaries, frozen code/data hashes, root tensor and every evaluator row's typed key, legal game path and independent proof replay. Exact state equality interner is collision-free by key equality/unique mixed ordinal, separate from legacy fingerprint. Runtime scope serial fresh Gomoku7; exact leaf quotient does not prove global DAG policy equivalence. Focused Rust regression and exact math rerun. No full CI or external agent.""",
    )
    commit(
        "C09",
        "Audit actual selected identity, game paths and frozen evidence",
        [f, D / "AUDIT127.json"],
    )
    print("AUDIT127", json.dumps(read(D / "AUDIT127.json")), flush=True)


def c10():
    write(
        D / "REPORT127.json",
        dict(
            dev=read(D / "SUMMARY_DEV_X1127.json"),
            arena=read(D / "SUMMARY_ARENA_X1127.json"),
            transfer=read(D / "TRANSFER127.json"),
            high=read(D / "HIGH_SUMMARY127.json"),
            default=read(D / "DEFAULT_SUMMARY127.json"),
            theory=read(D / "THEORY_CHECK127.json"),
            historical=read(D / "HISTORICAL127.json"),
            audit=read(D / "AUDIT127.json"),
            scope="typed game/evaluator/search state and actual physical TT alias; finite serial Gomoku7, no P2 generalization",
        ),
    )
    f = md(
        "REPORT127.md",
        """# Origin127
Parent """
        + BASE
        + """. Scoped exact interner and actual arena-pointer binding/visit audit in Native TT; W/H legacy graph, S/J strict evaluator-state graph, K terminal quotient, Q canonical root ordering. REPORT127.json numerical SSOT. Exact identity proof is distinct from correctness of search-statistic sharing; no claim of global graph policy equivalence or new adequate evaluator. High-budget FIX128 diagnostic separate. Global fingerprint cache disabled and unchanged. No default promotion.
""",
    )
    drift = md(
        "DRIFT127.md",
        """Original Git blobs 15f3a198,3bcaa435,7241ad0c re-read and matched. P1 decision-value controller requires correct information-state identity, exact evaluator equality rather than board shortcut; not universal posterior regret law. P2 same frozen evaluator, actual physical NN rows and CPU/score, prior P2 unchanged. P3 typed computational memory, exact leaf quotient and richer context (FEP/IIT-inspired only, no literal Phi/human signature). P4 actual node-address audit and exact interner, instrumentation overhead measured. No new thresholds beyond scoped comparison modes. Native agents NOT_RUN serial fallback. No new book pages claimed.
""",
    )
    nx = md(
        "NEXT127.md",
        """# Next
Read REPORT127.json and high-budget selected alias counters. If W16 differences remain mostly exact terminal merges, don't spend repeated cycles on low-budget TT bookkeeping. Use typed identity for subsequent resident subtree handoff; distinguish retained NN output, exact game certificate and biased visit/backup statistics. Test actual root promotion with same history and fresh-reference controls; audit evaluator call accounting and fixed additional budget. For H/W history effects use paired matched history-aware training data (real trajectories, same labels and group split) and adequately trained independent evaluators, not repeated tiny scratch pilots. Add actual high-budget alias witness regression where observed. Preserve old P2, original objective, rare-loss regressions. No automatic Origin128.
""",
    )
    commit(
        "C10",
        "Close typed state identity study and hand off",
        [f, D / "REPORT127.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
