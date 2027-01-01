from checkpoint117 import *
import experiment117 as ex, tail117 as tail, arena117 as arena
import collections as C


def env():
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin117_target_20261202"),
        CARGO_PROFILE_RELEASE_LTO="thin",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_BUILD_JOBS="4",
    )
    return e


def c07():
    g = read(D / "GATELOCK117.json")
    assert g["source_sha"] == sha(RUN / "CAUSALDEV117.jsonl")
    assert git("log", "-1", "--format=%s").startswith("research(origin117 C06)")
    with (RUN / "BUILD_FINAL117.log").open("w") as o:
        r = subprocess.run(
            ["cargo", "build", "--release", "--bin", "mcts_demo"],
            cwd=ROOT,
            env=env(),
            stdout=o,
            stderr=subprocess.STDOUT,
        )
    assert r.returncode == 0, (RUN / "BUILD_FINAL117.log").read_text()[-3000:]
    shutil.copy2(Path(env()["CARGO_TARGET_DIR"]) / "release/mcts_demo", ex.NEW)
    with (RUN / "GREEN_FINAL117.log").open("w") as o:
        r = subprocess.run(
            [str(ex.PY), str(D / "experiment117.py"), "smoke", str(ex.NEW)],
            cwd=ROOT,
            env=env(),
            stdout=o,
            stderr=subprocess.STDOUT,
        )
    assert r.returncode == 0, (RUN / "GREEN_FINAL117.log").read_text()[-3000:]
    for u, v in zip(read(RUN / "GREEN117.log"), read(RUN / "GREEN_FINAL117.log")):
        assert u["opening"] == v["opening"]
        for a in ex.ARMS:
            tail.same(u["arms"][a], v["arms"][a])
    fs = [
        D / "PLAN117.json",
        D / "experiment117.py",
        D / "tail117.py",
        D / "arena117.py",
        D / "coding_end117.py",
        D / "GATELOCK117.json",
        ROOT / "src/mcts/adaptive117.rs",
        ROOT / "src/mcts/adaptive117_weights.rs",
        ROOT / "src/mcts/proof111.rs",
        ROOT / "src/mcts/mod.rs",
        ROOT / "src/mcts/reinvest114.rs",
        ROOT / "scripts/p2/p2bench.py",
        ex.NEW,
        ex.PREFIT,
        ex.EV,
    ]
    write(
        D / "RUNFREEZE117.json",
        dict(
            files={str(f): sha(f) for f in fs},
            scope="C06 committed coefficients, prefit/final fixed-control exact parity; test independent",
        ),
    )
    s = tail.run("causaltest")
    pred = tail.test()
    w = read(D / "MATHHARNESS117.json")
    w["seq117_proposal"]["test"] = s
    w["seq117_proposal"]["prediction"] = pred
    write(D / "MATHHARNESS117.json", w)
    credit(
        "117:test:" + s["source_sha"],
        {
            "A": min(s["pairs"]["A__" + a]["mean"] for a in "PCFB"),
            "C": s["pairs"]["C__P"]["mean"],
            "F": s["pairs"]["F__C"]["mean"],
            "B": s["pairs"]["B__P"]["mean"],
        },
        24,
    )
    f = md(
        "C07.md",
        """After C06 coefficient publication, final native build and prefit/final fixed control identity. 24 independent roots, actual A branch choice matches fixed-policy receipts, proof values and query counts independently checked, two opponent tails averaged per root. Constant/resource/joint diagnostics on fixed test only, no tuning. Costs include separate proof query price and actual CPU. No generality claim.""",
    )
    commit(
        "C07",
        "Execute final native gate and independent two-opponent proof-choice test",
        [
            f,
            D / "RUNFREEZE117.json",
            D / "SUMMARY_CAUSALTEST117.json",
            D / "PREDICTION117.json",
            D / "arena117.py",
            D / "coding_end117.py",
        ],
    )
    print("TEST117", json.dumps(s), flush=True)
    print("PRED117", json.dumps(pred), flush=True)


def c08():
    for p, h in read(D / "RUNFREEZE117.json")["files"].items():
        assert sha(p) == h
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
    credit("117:arena:" + sha(D / "SUMMARY_ARENA117.json"), signals, 12)
    f = md(
        "C08.md",
        """120 actual games from 12 distinct opening families, paired colors, five contrasts A/P,A/B,A/C,B/P,F/C. Actual same evaluator and B5 backend; proof queries and certificates, action availability, physical NN and CPU. Verify masks and fitted values from frozen coefficients. No matched realized CPU or NI claim. Scope exploratory.""",
    )
    commit(
        "C08",
        "Execute paired native games against fixed computation actions",
        [f, D / "SUMMARY_ARENA117.json"],
    )
    print("ARENA_RESULT117", json.dumps(s), flush=True)


def c09():
    for s in ("causaldev", "causaltest"):
        f = D / ("SUMMARY_" + s.upper() + "117.json")
        h = sha(f)
        tail.summarize(s)
        assert sha(f) == h
    f = D / "PREDICTION117.json"
    h = sha(f)
    tail.test()
    assert sha(f) == h
    f = D / "SUMMARY_ARENA117.json"
    h = sha(f)
    arena.summarize()
    assert sha(f) == h
    for f, h in read(D / "RUNFREEZE117.json")["files"].items():
        assert sha(f) == h
    for f, h in read(D / "SOURCE117.json")["inputs"].items():
        assert sha(f) == h
    for f, h in read(D / "HISTORICAL117.json")["sources"].items():
        assert sha(f) == h
    assert git("rev-parse", "research/quartz-origin116-adaptive-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE117.json")["p2"]
    )
    tests = {}
    for name, pat in (
        ("ADAPT117", "mcts::adaptive117::tests"),
        ("ADAPT116", "mcts::adaptive116::tests"),
        ("PROOF", "mcts::proof111::tests"),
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
                env=env(),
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
    with (RUN / "THEORY_RECHECK117.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "math117.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK117.json") == read(D / "THEORY_CHECK117.json")
    ct = C.Counter()
    for k, v in read(D / "SUMMARY_ARENA117.json").items():
        ct["games"] += v["games"]
        for x in v["counts"].values():
            ct.update(x)
    write(
        D / "AUDIT117.json",
        dict(
            arena_counts=dict(ct),
            causal={
                s: tail.verify(tail.load(s), s) for s in ("causaldev", "causaltest")
            },
            rust_tests=tests,
            theory_rechecked=True,
            source_unchanged=True,
            python_compile=True,
            scope="same-context orthogonal exact reference and raw replay; no full CI/native subagent",
        ),
    )
    f = md(
        "C09.md",
        """Recompute all raw causal and arena summaries exactly; separate Python proof values and cap receipts, actual feature/mask/action replay, full legal terminal continuation replay and independent cost counts. Verify frozen binary, sources, historical inputs. Targeted old/new Rust tests, theory recheck and Python compile. No external reviewer or GPU/full CI.""",
    )
    commit(
        "C09",
        "Audit proof certificates, masked decisions and actual game data",
        [f, D / "AUDIT117.json"],
    )
    print("AUDIT117", json.dumps(read(D / "AUDIT117.json")), flush=True)


def c10():
    rows = {
        s: read(D / ("SUMMARY_" + s.upper() + "117.json"))
        for s in ("causaldev", "causaltest", "arena")
    }
    write(
        D / "REPORT117.json",
        dict(
            summaries=rows,
            theory=read(D / "THEORY_CHECK117.json"),
            historical=read(D / "HISTORICAL117.json"),
            prediction=read(D / "PREDICTION117.json"),
            gate=read(D / "GATELOCK117.json"),
            audit=read(D / "AUDIT117.json"),
            scope="exact local proof and feasible computation selection, exploratory two fixed opponents; not P2 generalization",
        ),
    )
    f = md(
        "REPORT117.md",
        """# Origin117
Parent """
        + BASE
        + """. Bounded local proof plus exact root overlay, hard computation-action feasibility mask, actual paired utility fit. Numerical SSOT REPORT117.json. B proof-only incurs no extra NN rows vs prefix, but has nonzero computation cost; query price experimental and CPU separately measured. A chooses STOP, NN continuation, valid focus or valid branch proof. Interpret independently the validity of certificates, empirical action benefit, cost and learned policy generalization. No promotion based on oracle alone. No new N1 training or GPU.
""",
    )
    drift = md(
        "DRIFT117.md",
        """Original Git blobs 15f3a198,3bcaa435,7241ad0c re-read and hash matched. P1 actual computation-type controller restores separate GM-like choice; exact proof information and estimated NN evidence distinct; action mask prevents unavailable focus. Runtime utility surrogate distinct from offline true outcomes. Original zero-tunable aspiration not established (ridge, prices, caps experimental). P2 frozen historic scope unchanged and same strong B5/readout. P3 FEP/IIT-inspired choice of complementary information vs cost, no human signature/biological equivalence. P4 physical NN and proof work receipts and CPU. Global bank preserved; proposal tempering explicit. Native subagent NOT_RUN, serial fallback. No default mutation.
""",
    )
    nx = md(
        "NEXT117.md",
        """# Next executable cycle
Use actual REPORT117 to decide whether bounded local proof changes decisions, merely confirms the incumbent, or consumes work without benefit. Retain sound certificates and corrected availability mask. If proof headroom is small, do not force more blind proof depth: make computation actions compare branch-specific refutation versus verification and actual cost, reuse incremental proof sharing and exact intervals, with matched solver controls. If A fails strongest fixed policy, increase paired development roots with independent opponent/model regimes and actual branch-local labels, not a threshold sweep. If proof-only is useful at same NN, test under matched actual CPU or a calibrated proof-work budget; new independent fully trained A1/C3L evaluator regimes with prereg NI remain open. Parallel resource reservations and GPU untested. Preserve test data; no automatic next cycle.
""",
    )
    commit(
        "C10",
        "Close scoped proof-choice cycle and preserve evidence-driven handoff",
        [f, D / "REPORT117.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
