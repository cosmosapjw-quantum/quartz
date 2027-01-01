from checkpoint129 import *
import experiment129 as ex, runner129 as r, timing129_repair as t
import collections as C


def sig(v):
    return 0.05 * (1 - v["physical_ratio"]) + 0.05 * (1 - v["cpu_ratio"])


def c07():
    assert git("log", "-1", "--format=%s").startswith("research(origin129 C06)")
    p = read(D / "PLAN129.json")
    fs = [
        D / x
        for x in (
            "PLAN129.json",
            "experiment129.py",
            "math129.py",
            "runner129.py",
            "smoke129.py",
            "WITNESS129.json",
            "coding_end129.py",
            "timing129.py",
        )
    ]
    fs += [
        ROOT / x
        for x in (
            "src/mcts/contract129.rs",
            "src/mcts/resident128.rs",
            "src/mcts/select.rs",
            "src/mcts/tt.rs",
            "src/mcts/identity127.rs",
            "src/mcts/mod.rs",
            "src/mcts_server.rs",
        )
    ] + [ex.NEW]
    for v in [*p["models"].values(), *p["panels"].values()]:
        assert sha(v["path"]) == v["sha256"]
        fs.append(Path(v["path"]))
    write(
        D / "RUNFREEZE129.json",
        dict(
            files={str(f): sha(f) for f in fs},
            scope="fixed native contraction and opening families before independent outcomes",
        ),
    )
    s = r.run("arena")
    credit(
        "129:arena:" + sha(D / "SUMMARY_ARENA_X1129.json"),
        {a: sig(s[a + "__" + b]) for a, b in (("D", "E"), ("T", "D"), ("U", "R"))},
        8,
    )
    w = read(D / "MATHHARNESS129.json")
    w["seq129_proposal"]["arena"] = s
    write(D / "MATHHARNESS129.json", w)
    f = md(
        "C07.md",
        """64 independent actual paired games, full semantic and live graph fingerprint parity D/E,T/D,U/R,T/F. Same frozen logical budget, same NN output sequence, physical cache rows checked; no strength credit. T/F combined cost separate, no double reward. No tuning or NI.""",
    )
    commit(
        "C07",
        "Verify independent exact graph and batch contractions",
        [
            f,
            D / "RUNFREEZE129.json",
            D / "SUMMARY_ARENA_X1129.json",
            D / "coding_end129.py",
            D / "timing129.py",
        ],
    )
    print("ARENA129", json.dumps(s), flush=True)


def c08():
    for f, h in read(D / "RUNFREEZE129.json")["files"].items():
        assert sha(f) == h
    tr = {m: r.summarize("transfer", m) for m in ("H128", "S128")}
    assert tr == read(D / "TRANSFER129.json")
    tim = t.audit()
    default = t.default()
    # Independent timing panel cost only, stress selected excluded.
    # B64/B128 same families, conservative weakest cost direction.
    signals = {}
    for a, b in (("D", "E"), ("T", "D")):
        vs = [
            p["ratios"][a + "__" + b]["cpu_ms"]
            for name, p in tim["panels"].items()
            if name.startswith("fresh")
        ]
        signals[a] = 0.05 * (1 - max(vs))
    credit("129:timing:" + sha(D / "TIMING_SUMMARY129.json"), signals, 6)
    w = read(D / "MATHHARNESS129.json")
    w["seq129_proposal"]["separate_transfer"] = tr
    w["seq129_proposal"]["timing"] = tim
    write(D / "MATHHARNESS129.json", w)
    f = md(
        "C08.md",
        """16 actual paired transfer games on the two Origin128 trained weak evaluators; 135 actual timing requests (6 fresh roots at B64/128 and 3 stress roots at B64, randomized order3 reps), digest off but trace retained; 6 old/new legacy requests. First C08 failed because witness selector requested up to4 but returned3; C05 narrative count corrected from4 to3, actual 79 contracted visits unchanged. Original 135 raw timing requests and transfer data retained without rerun. Audit derives exact panel cardinality from frozen inputs. Timing credit uses only independent fresh roots and weakest CPU contrast across two budgets. Stress and transfer separate, no new training adequacy or NI.""",
    )
    commit(
        "C08",
        "Measure exact transfer and matched cold-root timings",
        [
            f,
            D / "TRANSFER129.json",
            D / "SUMMARY_TRANSFER_H128129.json",
            D / "SUMMARY_TRANSFER_S128129.json",
            D / "TIMING_SUMMARY129.json",
            D / "DEFAULT_SUMMARY129.json",
            D / "timing129_repair.py",
            D / "coding_end129_finish.py",
        ],
    )
    print("TIMING129", json.dumps(tim), flush=True)
    print("TRANSFER129", json.dumps(tr), flush=True)
    print("DEFAULT129", json.dumps(default), flush=True)


def c09():
    for split, model in (
        ("dev", "X1"),
        ("arena", "X1"),
        ("transfer", "H128"),
        ("transfer", "S128"),
    ):
        f = D / ("SUMMARY_" + split.upper() + "_" + model + "129.json")
        h = sha(f)
        r.summarize(split, model)
        assert sha(f) == h
    for name, fn in (
        ("TIMING_SUMMARY129.json", t.audit),
        ("DEFAULT_SUMMARY129.json", t.audit_default),
    ):
        f = D / name
        h = sha(f)
        fn()
        assert sha(f) == h
    for f, h in read(D / "RUNFREEZE129.json")["files"].items():
        assert sha(f) == h
    for f, h in read(D / "SOURCE129.json")["inputs"].items():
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
    for f, h in read(D / "HISTORICAL129.json")["sources"].items():
        assert sha(f) == h
    assert git("rev-parse", "research/quartz-origin128-resident-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE129.json")["p2"]
    )
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin129_target_20261202"),
        CARGO_PROFILE_RELEASE_LTO="thin",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_BUILD_JOBS="4",
    )
    tests = {}
    for name, pat in (
        ("CONTRACT", "contract129"),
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
    with (RUN / "THEORY_RECHECK129.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "math129.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK129.json") == read(D / "THEORY_CHECK129.json")
    ct = C.Counter()
    matched = C.Counter()
    for f in D.glob("SUMMARY_*129.json"):
        for v in read(f).values():
            ct["games"] += v["games"]
            matched.update(v["matched"])
            for z in v["counts"].values():
                ct.update(z)
    assert ct["games"] == 104 and matched["equal"] == matched["common"]
    stress = 0
    for row in read(RUN / "WITNESS_RUN129.json"):
        h = row["root"]["h"]
        for z in row["arms"].values():
            r.verify(z, h, C.OrderedDict(), None)
        r.equal(row["arms"]["E"], row["arms"]["D"])
        r.equal(row["arms"]["D"], row["arms"]["T"])
        stress += r.get(row["arms"]["T"]).get("contraction129", {}).get("contracted", 0)
    assert stress > 0
    write(
        D / "AUDIT129.json",
        dict(
            total=dict(ct),
            matched=dict(matched),
            rust_tests=tests,
            python_compile=True,
            theory_rechecked=True,
            source_unchanged=True,
            stress_contracted=stress,
            scope="independent actual full paths/NN/proof and canonical graph fingerprint; direct bitwise focused moment test; digest not cryptographic proof; no full CI/GPU",
        ),
    )
    f = md(
        "C09.md",
        """Regenerate direct/timing/default summaries byte-identically and all actual paths, leaf keys, evaluator bytes, root backups, proof readout, LRU and contraction block membership. Whole live graph fingerprints equal for every paired searched move. Focused native bitwise arithmetic and regression tests, math rerun, frozen hashes. Stress contraction separate. No full CI or independent native reviewer.""",
    )
    commit(
        "C09",
        "Audit exact logical contraction and actual numerical evidence",
        [f, D / "AUDIT129.json"],
    )
    print("AUDIT129", json.dumps(read(D / "AUDIT129.json")), flush=True)


def c10():
    write(
        D / "REPORT129.json",
        dict(
            dev=read(D / "SUMMARY_DEV_X1129.json"),
            arena=read(D / "SUMMARY_ARENA_X1129.json"),
            transfer=read(D / "TRANSFER129.json"),
            timing=read(D / "TIMING_SUMMARY129.json"),
            default=read(D / "DEFAULT_SUMMARY129.json"),
            theory=read(D / "THEORY_CHECK129.json"),
            historical=read(D / "HISTORICAL129.json"),
            audit=read(D / "AUDIT129.json"),
            scope="exact graph-only selection and certified terminal path recurrence, no new strength or universal speed claim",
        ),
    )
    f = md(
        "REPORT129.md",
        """# Origin129
Parent """
        + BASE
        + """. D delays actual board reconstruction until paid leaf; T adds exact interval-certified repeated terminal path; E/F baseline, U/R resident statistics aliases. Same logical visits and evaluator/proof sequence, graph fingerprint parity. REPORT129.json numerical SSOT. All scope CPU serial full history/strict graph, common B64 PUCT+W proof. Stress from prior data not independent. C05 witness count text said4; actual selected roots3, 79 contracted visits, corrected at C08. Timing count audit repair preserved original raw results. Timing digest off but trace retained; whole CPU includes evaluator, proof, server/client overhead. No production promotion or new training. See NEXT129.md.
""",
    )
    drift = md(
        "DRIFT129.md",
        """Original Git blobs 15f3a198,3bcaa435,7241ad0c verified. P1: deterministic terminal observation provides zero new observation information, but changes decision dynamics via visits; exact computational quotient reduces actual work without changing policy. P2: physical NN and CPU measured separately, E retained and prior P2 unchanged. P3: controller can identify and contract a deterministic computation option, FEP/IIT-inspired information acquisition/combination only, no literal Phi or calibrated posterior. P4: actual graph walk, local exact IEEE recurrence and TT audit. No default promotion, native subagent NOT_RUN, no new book pages claimed.
""",
    )
    nx = md(
        "NEXT129.md",
        """# Next
Read REPORT129.json. Compare board-actions removed to actual CPU/loop cost. If interval blocks rare, do not add arbitrary batch horizons or claim visit savings. Reuse exact graph walk as substrate for actual cost-aware action selection; investigate exact solved value propagation with distinct solved metadata (not pseudo-sample evidence), stop/continue/reinvest under equal physical NN caps and actual opponent continuation utility. Use full path receipts to distinguish free repeated but nonconsecutive terminal cycles, derive event-driven per-node priority certificates only where actual cost useful. Combine exact E memory; next meaningful evaluator improvement requires stronger teacher and multi-seed history-consistent training, not a third weak pilot. Original P2 unchanged; no automatic Origin130.
""",
    )
    commit(
        "C10",
        "Close exact contraction and hand off next decision-value research",
        [f, D / "REPORT129.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
