from checkpoint126 import *
import experiment126 as ex, runner126 as r
import collections as C


def signal(v):
    return 0.05 * (1 - v["physical_ratio"]) + 0.05 * (1 - v["cpu_ratio"])


def c07():
    assert git("log", "-1", "--format=%s").startswith("research(origin126 C06)")
    p = read(D / "PLAN126.json")
    fs = [
        D / x
        for x in (
            "PLAN126.json",
            "experiment126.py",
            "math126.py",
            "runner126.py",
            "coding_end126.py",
        )
    ]
    fs += [
        ROOT / x
        for x in (
            "quartz/memory126.py",
            "quartz/torch_inference_runtime.py",
            "src/mcts_server.rs",
            "scripts/p2/p2bench.py",
        )
    ] + [ex.NEW]
    for v in [*p["models"].values(), *p["panels"].values()]:
        assert sha(v["path"]) == v["sha256"]
        fs.append(Path(v["path"]))
    write(
        D / "RUNFREEZE126.json",
        dict(
            files={str(f): sha(f) for f in fs},
            scope="frozen exact cache and history modes before independent arena, no fit/tuning",
        ),
    )
    s = r.run("arena")
    sig = {
        a: signal(s[a + "__" + b])
        for a, b in (("C", "W"), ("R", "H"), ("P", "R"), ("M", "H"))
    }
    sig["H"] = s["H__W"]["score"] - 0.5 + signal(s["H__W"])
    credit("126:arena:" + sha(D / "SUMMARY_ARENA_X1126.json"), sig, 12)
    w = read(D / "MATHHARNESS126.json")
    w["seq126_proposal"]["arena"] = s
    write(D / "MATHHARNESS126.json", w)
    f = md(
        "C07.md",
        """Independent 144 actual games, full input/output bytes and logical/physical row accounting. W/C reset exact alias, H/R/P/M history exact aliases; H/W representation effect separate, P/X exploratory nonalias. Exact mirrored games verify all requests and proof paths. Board-only collision opportunity and actual output discrepancies measured without using incorrect keys. No policy fit or change.""",
    )
    commit(
        "C07",
        "Validate independent actual history and memory contrasts",
        [
            f,
            D / "RUNFREEZE126.json",
            D / "SUMMARY_ARENA_X1126.json",
            D / "coding_end126.py",
        ],
    )
    print("ARENA126", json.dumps(s), flush=True)


def c08():
    for f, h in read(D / "RUNFREEZE126.json")["files"].items():
        assert sha(f) == h
    transfer = {m: r.run("transfer", m) for m in ("A1_11331", "C3L_11331")}
    extra = r.run("timing")
    write(D / "TRANSFER126.json", transfer)
    write(D / "A1_COMPARISON126.json", extra)
    w = read(D / "MATHHARNESS126.json")
    w["seq126_proposal"]["separate_transfer"] = transfer
    w["seq126_proposal"]["separate_A1"] = extra
    write(D / "MATHHARNESS126.json", w)
    f = md(
        "C08.md",
        """32 actual exact transfer games P/H on two previous frozen scratch models,8 exploratory direct P vs A1 historical anchor games. Both sides use same fixed evaluator per comparison, no cross-game memory. Whole move CPU/wall include tracing, begin/end and prune; model identity checks between games excluded. Transfer regimes stored separately rather than double-crediting as same population. No uninstrumented performance claim.""",
    )
    commit(
        "C08",
        "Measure separate evaluator transfer and A1 comparator",
        [
            f,
            D / "TRANSFER126.json",
            D / "A1_COMPARISON126.json",
            D / "SUMMARY_TRANSFER_A1_11331126.json",
            D / "SUMMARY_TRANSFER_C3L_11331126.json",
            D / "SUMMARY_TIMING_X1126.json",
        ],
    )
    print("TRANSFER126", json.dumps(transfer), flush=True)
    print("A1_126", json.dumps(extra), flush=True)


def c09():
    for split, model in (
        ("dev", "X1"),
        ("arena", "X1"),
        ("transfer", "A1_11331"),
        ("transfer", "C3L_11331"),
        ("timing", "X1"),
    ):
        f = D / ("SUMMARY_" + split.upper() + "_" + model + "126.json")
        h = sha(f)
        r.summarize(split, model)
        assert sha(f) == h
    for f, h in read(D / "RUNFREEZE126.json")["files"].items():
        assert sha(f) == h
    for f, h in read(D / "SOURCE126.json")["inputs"].items():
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
    for f, h in read(D / "HISTORICAL126.json")["sources"].items():
        assert sha(f) == h
    assert git("rev-parse", "research/quartz-origin125-paid-prefix-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE126.json")["p2"]
    )
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin126_target_20261202"),
        CARGO_PROFILE_RELEASE_LTO="thin",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_BUILD_JOBS="4",
    )
    tests = {}
    for name, pat in (
        ("HISTORY", "history126"),
        ("PREFIX", "mcts::prefix125::tests"),
        ("PROOF", "mcts::proof111::tests"),
        ("ADAPT117", "mcts::adaptive117::tests"),
        ("ADAPT116", "mcts::adaptive116::tests"),
        ("CAUSAL", "mcts::causal115::tests"),
        ("REINVEST", "mcts::reinvest114::tests"),
        ("META", "mcts::meta::tests"),
        ("SELECT", "mcts::select::tests"),
        ("GOMOKU", "games::gomoku::tests"),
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
        [
            sys.executable,
            "-m",
            "py_compile",
            *[str(f) for f in D.glob("*.py")],
            str(ROOT / "quartz/memory126.py"),
            str(ROOT / "quartz/torch_inference_runtime.py"),
            str(ROOT / "scripts/p2/p2bench.py"),
        ],
        check=True,
    )
    with (RUN / "THEORY_RECHECK126.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "math126.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK126.json") == read(D / "THEORY_CHECK126.json")
    # existing inference helper tests; if pytest unavailable, record blocker.
    log = RUN / "REG_TORCH_RUNTIME.log"
    test_env = os.environ.copy()
    test_env.pop("QUARTZ_NO_COMPILE", None)
    test_env.pop("QUARTZ_DISABLE_COMPILE", None)
    with log.open("w") as o:
        rr = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "tests/test_torch_inference_runtime.py",
            ],
            cwd=ROOT,
            env=test_env,
            stdout=o,
            stderr=subprocess.STDOUT,
        )
    pyt = (
        "PASS"
        if rr.returncode == 0
        else (
            "BLOCKED_PYTEST_MISSING"
            if "No module named pytest" in log.read_text()
            else "FAIL"
        )
    )
    assert pyt != "FAIL", log.read_text()[-3000:]
    for k, gs in read(RUN / "SMOKE126.json").items():
        a, b = k.split("__")
        for g in gs:
            r.verify(g, a, b)
        r.parity(*gs)
    ct = C.Counter()
    peak = 0
    for f in D.glob("SUMMARY_*126.json"):
        for v in read(f).values():
            ct["games"] += v["games"]
            ct["parity_moves"] += v["parity_moves"]
            for z in v["counts"].values():
                ct.update(z)
                peak = max(peak, z.get("peak_entries", 0))
    assert ct["games"] == 248
    ct["peak_entries"] = peak
    write(
        D / "AUDIT126.json",
        dict(
            total=dict(ct),
            rust_tests=tests,
            python_compile=True,
            torch_runtime_regression=pyt,
            theory_rechecked=True,
            source_unchanged=True,
            scope="independent complete per-game raw tensor, output and exact LRU replay; full default CI/GPU not run",
        ),
    )
    f = md(
        "C09.md",
        """Byte-identical reproduction of all actual summaries, full tensor key/outputs and LRU replay, real root-history reconstruction, model identity and physical hook accounting, exact proof paths and mirror parity. Frozen inputs/code and prior base objects verified; Rust focused regressions, Python compile and existing inference helper regression status recorded. First run inherited the experiment eager flags and failed three compile-expectation tests; clean-env direct control passed8, isolated regression child environment repairs the test harness only; original failure log preserved, frozen sources and experimental data unchanged. No independent native reviewer/full CI/GPU. Trace size/timing overhead and frozen single-row scope explicit.""",
    )
    commit(
        "C09",
        "Audit actual history identity, LRU, and physical evaluator economy",
        [f, D / "AUDIT126.json", D / "coding_end126_repair.py"],
    )
    print("AUDIT126", json.dumps(read(D / "AUDIT126.json")), flush=True)


def c10():
    dev = read(D / "SUMMARY_DEV_X1126.json")
    ar = read(D / "SUMMARY_ARENA_X1126.json")
    tr = read(D / "TRANSFER126.json")
    extra = read(D / "A1_COMPARISON126.json")
    write(
        D / "REPORT126.json",
        dict(
            dev=dev,
            arena=ar,
            transfer=tr,
            A1=extra,
            theory=read(D / "THEORY_CHECK126.json"),
            historical=read(D / "HISTORICAL126.json"),
            audit=read(D / "AUDIT126.json"),
            scope="fixed W search, exact per-game evaluator memory, optional actual move history; finite paired CPU batch1 experiments, no P2 generalization",
        ),
    )
    f = md(
        "REPORT126.md",
        """# Origin126
Parent """
        + BASE
        + """. Full tensor identity at torch forward boundary; board-reset W/C, validated actual-history H/M/R/P. Per-game cold memory, exact outputs, reachable colored-mask pruning, bounded LRU128. H/W input-representation change is not a semantic alias. REPORT126.json numerical SSOT. Physical forward rows separate from logical engine requests, unchanged search budgets. Existing global cache and default request path unmodified. TT history alias independent issue not repaired. Prior free-backup runs not enough for full-path contraction, not implemented. No default promotion, GPU, parallel guarantee or new adequately trained evaluator.
""",
    )
    drift = md(
        "DRIFT126.md",
        """Original Git blobs 15f3a198,3bcaa435,7241ad0c re-read and hashes matched. P1: exact evaluator-input identity yields zero reference decision distortion for reused observations; computational cost depends on retained reachable memory. Not universal posterior simple-regret law. P2: actual physical NN rows vs logical calls, same evaluator and W/X/A1 controls; prior scoped P2 unchanged. P3: separate computation memory controller with game-dynamic reachable support and full input channel binding (FEP/IIT-inspired only). P4: bounded LRU and per-game reset, actual whole CPU/wall including trace overhead. Book anchors inherited. Native agents NOT_RUN serial fallback. No default change or new independent evaluator training.
""",
    )
    nx = md(
        "NEXT126.md",
        """# Next cycle
Use REPORT126.json and AUDIT126.json. Distinguish exact reuse hit opportunity under full history from representation change H/W. If hit rate low, do not increase arbitrary cache or hide false board-only reuse. Investigate actual TT history alias and consistent history-aware training/evaluation with same checkpoint controls; train a sufficiently strong independent history-aware evaluator if resources permit. Next derive paid/free exact-path contraction only after actual path identities and controller checkpoint invariance are recorded, using full MCTS paths, not root index. Explore retained resident subtree with history-sensitive encoder identity and independent evaluator output cache; fair W/X/A1 at same realized costs, preregister NI. Preserve rare-loss regression and original P2. No automatic Origin127.
""",
    )
    commit(
        "C10",
        "Close exact history-aware memory study and hand off",
        [f, D / "REPORT126.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
