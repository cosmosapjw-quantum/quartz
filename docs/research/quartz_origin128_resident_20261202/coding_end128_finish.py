from checkpoint128 import *
import experiment128 as ex, runner128 as r, replay128 as rp
import collections as C


def sig(v):
    return (
        v["score"]
        - 0.5
        + 0.05 * (1 - v["physical_ratio"])
        + 0.05 * (1 - v["cpu_ratio"])
    )


def c07():
    assert git("log", "-1", "--format=%s").startswith("research(origin128 C06)")
    p = read(D / "PLAN128.json")
    fs = [
        D / x
        for x in (
            "PLAN128.json",
            "experiment128.py",
            "math128.py",
            "runner128.py",
            "replay128.py",
            "coding_end128.py",
        )
    ]
    fs += [
        ROOT / x
        for x in (
            "src/mcts/resident128.rs",
            "src/mcts/mod.rs",
            "src/mcts/tt.rs",
            "src/mcts_server.rs",
        )
    ] + [ex.NEW]
    for v in [*p["models"].values(), *p["panels"].values()]:
        assert sha(v["path"]) == v["sha256"]
        fs.append(Path(v["path"]))
    write(
        D / "RUNFREEZE128.json",
        dict(
            files={str(f): sha(f) for f in fs},
            scope="fixed resident variants and independent openings before arena outcomes",
        ),
    )
    s = r.run("arena")
    credit(
        "128:arena:" + sha(D / "SUMMARY_ARENA_X1128.json"),
        {
            a: sig(s[a + "__" + b])
            for a, b in (("E", "F"), ("C", "F"), ("R", "F"), ("L", "R"), ("A", "R"))
        },
        10,
    )
    w = read(D / "MATHHARNESS128.json")
    w["seq128_proposal"]["arena"] = s
    write(D / "MATHHARNESS128.json", w)
    f = md(
        "C07.md",
        """100 actual independent paired games, F/E exact evaluation alias, C/R/L/A distinct resident policies. Same additional visits for F/E/C/R; L/A count-credit mechanisms tested separately. Full native receipt and independent per-game path, evaluator, proof replay, physical/logical cost. No retuning or NI.""",
    )
    commit(
        "C07",
        "Execute independent actual resident and fresh comparisons",
        [
            f,
            D / "RUNFREEZE128.json",
            D / "SUMMARY_ARENA_X1128.json",
            D / "coding_end128.py",
            D / "replay128.py",
        ],
    )
    print("ARENA128", json.dumps(s), flush=True)


def c08():
    for f, h in read(D / "RUNFREEZE128.json")["files"].items():
        assert sha(f) == h
    tr = {m: r.run("transfer", m) for m in ("A1_11331", "C3L_11331")}
    write(D / "TRANSFER128.json", tr)
    re = rp.run()
    print("REPLAY128", json.dumps(re), flush=True)
    w = read(D / "MATHHARNESS128.json")
    w["seq128_proposal"]["separate_transfer"] = tr
    w["seq128_proposal"]["replay"] = re
    w["seq128_proposal"]["paired_training_diagnostics"] = read(D / "TRAIN128.json")
    write(D / "MATHHARNESS128.json", w)
    # Training is a separate task; an actual paired data/model result may be
    # attached before this checkpoint. Never synthesize successful training.
    trainfiles = []
    if (D / "TRAIN128.json").exists():
        trainfiles = [D / "TRAIN128.json", D / "train128.py", D / "TRAINLOCK128.json"]
    f = md(
        "C08.md",
        """32 actual transfer games on two previous frozen scratch evaluators, four actual F/F trajectories with each resident policy replayed at the same reached black roots; all legal paths/NN/proof states verified. Separate evaluator regime and replay, no duplicate strength credit. Paired history data/training scope recorded in TRAIN128.json if available; no adequacy assertion from training alone.""",
    )
    commit(
        "C08",
        "Measure matched trajectory replay and evaluator transfer",
        [
            f,
            D / "TRANSFER128.json",
            D / "REPLAY_SUMMARY128.json",
            D / "SUMMARY_TRANSFER_A1_11331128.json",
            D / "SUMMARY_TRANSFER_C3L_11331128.json",
            D / "coding_end128_finish.py",
            *trainfiles,
        ],
    )
    print("TRANSFER128", json.dumps(tr), flush=True)


def c09():
    for split, model in (
        ("dev", "X1"),
        ("arena", "X1"),
        ("transfer", "A1_11331"),
        ("transfer", "C3L_11331"),
    ):
        f = D / ("SUMMARY_" + split.upper() + "_" + model + "128.json")
        h = sha(f)
        r.summarize(split, model)
        assert sha(f) == h
    f = D / "REPLAY_SUMMARY128.json"
    h = sha(f)
    rp.audit()
    assert sha(f) == h
    for f, h in read(D / "RUNFREEZE128.json")["files"].items():
        assert sha(f) == h
    for f, h in read(D / "SOURCE128.json")["inputs"].items():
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
    for f, h in read(D / "HISTORICAL128.json")["sources"].items():
        assert sha(f) == h
    assert git("rev-parse", "research/quartz-origin127-typed-identity-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE128.json")["p2"]
    )
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin128_target_20261202"),
        CARGO_PROFILE_RELEASE_LTO="thin",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_BUILD_JOBS="4",
    )
    tests = {}
    for name, pat in (
        ("RESIDENT", "resident128"),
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
    with (RUN / "THEORY_RECHECK128.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "math128.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK128.json") == read(D / "THEORY_CHECK128.json")
    ct = C.Counter()
    matched = C.Counter()
    for f in D.glob("SUMMARY_*128.json"):
        for v in read(f).values():
            ct["games"] += v["games"]
            matched.update(v["matched"])
            for z in v["counts"].values():
                ct.update(z)
    assert ct["games"] == 172
    training = None
    if (D / "TRAIN128.json").exists():
        import train128

        training = train128.audit()
    write(
        D / "AUDIT128.json",
        dict(
            total=dict(ct),
            matched=dict(matched),
            rust_tests=tests,
            python_compile=True,
            theory_rechecked=True,
            source_unchanged=True,
            training=training,
            scope="independent actual paths and exact typed evaluator input, proof replay and cost; no full CI/GPU or native reviewer",
        ),
    )
    f = md(
        "C09.md",
        """Reproduce all direct and matched trajectory summaries and freeze hashes, exact independent full selected path/leaf key and NN bytes, sign/backup and proof replay, per-turn logical/physical count. Focused native regression and exact finite math rerun. If paired training present, verify data and model hashes and heldout metrics. No full CI/GPU or independent native reviewer.""",
    )
    commit(
        "C09",
        "Audit actual resident state and per-request computation accounting",
        [f, D / "AUDIT128.json"],
    )
    print("AUDIT128", json.dumps(read(D / "AUDIT128.json")), flush=True)


def c10():
    tr = read(D / "TRAIN128.json") if (D / "TRAIN128.json").exists() else None
    write(
        D / "REPORT128.json",
        dict(
            dev=read(D / "SUMMARY_DEV_X1128.json"),
            arena=read(D / "SUMMARY_ARENA_X1128.json"),
            transfer=read(D / "TRANSFER128.json"),
            replay=read(D / "REPLAY_SUMMARY128.json"),
            theory=read(D / "THEORY_CHECK128.json"),
            historical=read(D / "HISTORICAL128.json"),
            audit=read(D / "AUDIT128.json"),
            training=tr,
            scope="new common fixed B64 PUCT+W proof and strict full-history resident; no P2 generalization",
        ),
    )
    f = md(
        "REPORT128.md",
        """# Origin128
Parent """
        + BASE
        + """. F fresh, E exact evaluator-only memory, C structural graph reuse with cold statistics, R warm full additional, L full count credit, A partial inertia-aware credit. Native new opt-in serial protocol and actual game handoff, complete selected path trace and exact input ledger. REPORT128.json numerical SSOT. Clear on root certificate and failed promotion; no intermediate eval; fresh fallback raw evaluator. New comparator B64 PUCT+W proof, not old W16. No default promotion or universal speed/strength/NI claim. Paired training independent scope and adequacy in numerical record.
""",
    )
    drift = md(
        "DRIFT128.md",
        """Original Git blobs 15f3a198,3bcaa435,7241ad0c verified. P1 computational memory value vs inherited decision inertia, exact pooled-return identity not calibrated posterior regret. P2 same frozen evaluator, physical forward and new visit ledger, no new scoped NI. P3 independent GM-type controller chooses retained graph/statistics and additional computation based on actual state; FEP/IIT-inspired risk/information channels, not literal biology/Phi. P4 actual resident path and graph reset costs, no zero-allocation or parallel claim. Original P2 unchanged. Source path cleanup and initial IPC stall preserved. Native agents NOT_RUN, serial fallback. No new book pages claimed.
""",
    )
    nx = md(
        "NEXT128.md",
        """# Next
Use REPORT128.json. Compare actual retained-expanded frequency, oldN and new physical rows: if full warm/credit hurts, use observed actual same-trajectory decisions and proof consequences to construct a cost-aware admission policy, not extra arbitrary budget knobs. Preserve F/E exact semantics; distinguish retained priors/expanded topology from biased statistics. Full path receipts now allow actual consecutive terminal path contraction research: prove unchanged PUCT choice and all intermediate state/RTT/controller effects before aggregating. If paired history training insufficient, increase actual independent teacher/seed training and use group/board split and exact tactical assessment, not train-test leakage. Preregister same-evaluator P2 contrast and match realized costs. No automatic Origin129.
""",
    )
    commit(
        "C10",
        "Close scoped actual resident search and hand off",
        [f, D / "REPORT128.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
