from checkpoint116 import *
import experiment116 as ex, tail116 as tail, arena116 as arena
import collections as C


def env():
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin116_target_20261202"),
        CARGO_PROFILE_RELEASE_LTO="thin",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_BUILD_JOBS="4",
    )
    return e


def c07():
    # The trained coefficients are already committed and published at C06.
    g = read(D / "GATELOCK116.json")
    assert g["source_sha"] == sha(RUN / "CAUSALDEV116.jsonl")
    assert git("log", "-1", "--format=%s").startswith("research(origin116 C06)")
    with (RUN / "BUILD_FINAL116.log").open("w") as o:
        r = subprocess.run(
            ["cargo", "build", "--release", "--bin", "mcts_demo"],
            cwd=ROOT,
            env=env(),
            stdout=o,
            stderr=subprocess.STDOUT,
        )
    assert r.returncode == 0, (RUN / "BUILD_FINAL116.log").read_text()[-3000:]
    shutil.copy2(Path(env()["CARGO_TARGET_DIR"]) / "release/mcts_demo", ex.NEW)
    with (RUN / "GREEN_FINAL116.log").open("w") as o:
        r = subprocess.run(
            [str(ex.PY), str(D / "experiment116.py"), "smoke", str(ex.NEW)],
            cwd=ROOT,
            env=env(),
            stdout=o,
            stderr=subprocess.STDOUT,
        )
    assert r.returncode == 0, (RUN / "GREEN_FINAL116.log").read_text()[-3000:]
    old = read(RUN / "GREEN116.log")
    new = read(RUN / "GREEN_FINAL116.log")
    for u, v in zip(old, new):
        assert u["opening"] == v["opening"]
        for a in ex.ARMS:
            tail.same_policy(u["arms"][a], v["arms"][a])
    files = [
        D / "PLAN116.json",
        D / "experiment116.py",
        D / "tail116.py",
        D / "arena116.py",
        D / "coding_end116.py",
        D / "GATELOCK116.json",
        ROOT / "src/mcts/adaptive116.rs",
        ROOT / "src/mcts/adaptive116_weights.rs",
        ROOT / "src/mcts/mod.rs",
        ROOT / "src/mcts/reinvest114.rs",
        ROOT / "scripts/p2/p2bench.py",
        ex.NEW,
        ex.PREFIT,
        ex.EV,
    ]
    write(
        D / "RUNFREEZE116.json",
        dict(
            files={str(f): sha(f) for f in files},
            scope="weights locked in C06; fixed controls exact parity on six roots; separate final binary",
        ),
    )
    s = tail.run("causaltest")
    pred = tail.test()
    w = read(D / "MATHHARNESS116.json")
    w["seq116_proposal"]["test_causal"] = s
    w["seq116_proposal"]["prediction"] = pred
    write(D / "MATHHARNESS116.json", w)
    credit(
        "116:test:" + s["source_sha"],
        {
            "A": min(s["pairs"]["A__" + a]["mean"] for a in "PCF"),
            "C": s["pairs"]["C__P"]["mean"],
            "F": s["pairs"]["F__P"]["mean"],
            "R": s["pairs"]["R__U"]["mean"],
        },
        24,
    )
    f = md(
        "C07.md",
        """Development coefficients committed and published before new test. Rebuild and compare fixed P/C/F/R/U actual native outputs and complete steps on same six smoke roots prefit/final. 24 independent deeper roots, actual A action and branch identity compared to P/C/F; independent feature/score recomputation, fixed-tail terminal utility and price sensitivity. Compare constant/resource/joint predictors only as descriptive on fixed labels; no test tuning. A native learned gate, not offline-only replay. Causal evidence scope not whole-game performance.""",
    )
    commit(
        "C07",
        "Execute final native gate and independent actual causal panel",
        [
            f,
            D / "RUNFREEZE116.json",
            D / "SUMMARY_CAUSALTEST116.json",
            D / "PREDICTION116.json",
            D / "arena116.py",
            D / "coding_end116.py",
        ],
    )
    print("TEST116", json.dumps(s), flush=True)
    print("PRED116", json.dumps(pred), flush=True)


def c08():
    for f, h in read(D / "RUNFREEZE116.json")["files"].items():
        assert sha(f) == h
    s = arena.run()
    sig = {}
    for k, v in s.items():
        a, b = k.split("__")
        z = (
            (v["score"] - 0.5)
            + 0.05 * (1 - v["ec_ratio"])
            + 0.05 * (1 - v["cpu_ratio"])
        )
        sig[a] = min(sig.get(a, z), z)
    credit("116:arena:" + sha(D / "SUMMARY_ARENA116.json"), sig, 16)
    f = md(
        "C08.md",
        """Actual 160 games, 16 fresh opening families both roles, five direct comparisons A/P,A/C,A/F,R/U,C/R. Same final binary, EXIT1, B5, exact root and common visit contracts. Actual native gate decisions and costs, feature and step checks, exploratory paired opening bootstrap. R/U holds no-early-stop fixed; C/R holds exact readout fixed. No NI claim or actual realized equal cost. Shared-host CPU descriptive.""",
    )
    commit(
        "C08",
        "Execute actual native arena with matched readout and acquisition controls",
        [f, D / "SUMMARY_ARENA116.json"],
    )
    print(
        "ARENA_RESULT116",
        json.dumps(
            {
                k: {
                    i: v[i]
                    for i in (
                        "games",
                        "score",
                        "score_ci",
                        "ec_ratio",
                        "cpu_ratio",
                        "counts",
                    )
                }
                for k, v in s.items()
            }
        ),
        flush=True,
    )


def audit_exact():
    ct = C.Counter()

    def check(z, a, b, pl):
        r = ex.audit(z, a)
        ct.update(requests=1, rows=z["rows"])
        if not r:
            ct["pre_root_cert"] += 1
            return
        ct.update(
            receipts=1,
            steps=len(r["steps"]),
            forced=sum(t["forced"] for t in r["steps"]),
        )
        if r["reason"] in ("exact_win", "all_exact"):
            aa = sum(1 << i for i, v in enumerate(b) if v == pl)
            bb = sum(1 << i for i, v in enumerate(b) if v == -pl)

            def value(m):
                x, y = bb, aa | 1 << m
                v = ex.terminal(x, y, 7, 4)
                if v is None:
                    v = ex.dec(x, y, 7, 4, 49)[0]
                return None if v is None else -v

            v = value(z["best"])
            if r["reason"] == "exact_win":
                assert v == 1
            else:
                vs = [value(m) for m in range(49) if not b[m]]
                assert all(x is not None for x in vs) and v == max(vs)
            ct["exact_independent"] += 1

    for f in sorted((RUN / "arena").glob("*.jsonl")):
        x, y = f.stem.split("__")
        for l in f.open():
            g = json.loads(l)
            b = [0] * 49
            pl = 1
            for m in map(int, g["opening_id"].split("_")[1:]):
                b[m] = pl
                pl = -pl
            ct["games"] += 1
            for z in g["moves"]:
                check(z, x if z["side"] == "X" else y, b, pl)
                b[z["best"]] = pl
                pl = -pl
    for split in ("causaldev", "causaltest"):
        for row in tail.load(split):
            b = [0] * 49
            for i, m in enumerate(row["opening"]["moves"]):
                b[m] = 1 if i % 2 == 0 else -1
            for a, z in row["arms"].items():
                check(z, a, b, 1)
    return dict(ct)


def c09():
    for s in ("causaldev", "causaltest"):
        f = D / ("SUMMARY_" + s.upper() + "116.json")
        h = sha(f)
        tail.summarize(s)
        assert sha(f) == h
    f = D / "PREDICTION116.json"
    h = sha(f)
    tail.test()
    assert sha(f) == h
    f = D / "SUMMARY_ARENA116.json"
    h = sha(f)
    arena.summarize()
    assert sha(f) == h
    for f, h in read(D / "RUNFREEZE116.json")["files"].items():
        assert sha(f) == h
    for f, h in read(D / "SOURCE116.json")["inputs"].items():
        assert sha(f) == h
    for f, h in read(D / "HISTORICAL116.json")["sources"].items():
        assert sha(f) == h
    assert git("rev-parse", "research/quartz-origin115-causal-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE116.json")["p2"]
    )
    names = (
        ("ADAPTREG116", "mcts::adaptive116::tests"),
        ("CAUSALREG116", "mcts::causal115::tests"),
        ("REINVESTREG116", "mcts::reinvest114::tests"),
        ("PROOFREG116", "mcts::proof111::tests"),
        ("METAREG116", "mcts::meta::tests"),
        ("SELECTREG116", "mcts::select::tests"),
    )
    for n, test in names:
        with (RUN / (n + ".log")).open("w") as o:
            r = subprocess.run(
                [
                    "cargo",
                    "test",
                    "--release",
                    "--bin",
                    "mcts_demo",
                    test,
                    "--",
                    "--test-threads=2",
                ],
                cwd=ROOT,
                env=env(),
                stdout=o,
                stderr=subprocess.STDOUT,
            )
        assert r.returncode == 0, (RUN / (n + ".log")).read_text()[-3000:]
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
    with (RUN / "THEORY_RECHECK116.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "math116.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK116.json") == read(D / "THEORY_CHECK116.json")
    ct = audit_exact()
    assert ct["games"] == 160
    write(
        D / "AUDIT116.json",
        dict(
            counts=ct,
            causal={
                s: tail.verify(tail.load(s), s) for s in ("causaldev", "causaltest")
            },
            theory_rechecked=True,
            python_compile=True,
            rust_tests={
                n: (RUN / (n + ".log")).read_text().splitlines()[-2:] for n, _ in names
            },
            source_unchanged=True,
            scope="orthogonal raw replay, same-context reference, no full CI or external subagent",
        ),
    )
    f = md(
        "C09.md",
        """Recompute all raw summaries and prediction bytes; independent root exact proof checks, complete per-arm feature and cost replay, native A vs selected fixed action identity on heldout roots. Source and binary hashes preserved, focused old/new Rust tests, Python compile and rational theory rerun. No full CI/GPU. Actual causal gate may alias fixed policy; no generality or causal population claim.""",
    )
    commit(
        "C09",
        "Audit actual native gate, exact proof stops and all game records",
        [f, D / "AUDIT116.json"],
    )
    print("AUDIT116", json.dumps(read(D / "AUDIT116.json")), flush=True)


def c10():
    summaries = {
        s: read(D / ("SUMMARY_" + s.upper() + "116.json"))
        for s in ("causaldev", "causaltest", "arena")
    }
    write(
        D / "REPORT116.json",
        dict(
            summaries=summaries,
            theory=read(D / "THEORY_CHECK116.json"),
            historical=read(D / "HISTORICAL116.json"),
            weights=read(D / "GATELOCK116.json"),
            prediction=read(D / "PREDICTION116.json"),
            audit=read(D / "AUDIT116.json"),
            scope="bounded native causal adaptation, same evaluator and proof backend; no NI or independent evaluator generalization",
        ),
    )
    f = md(
        "REPORT116.md",
        """# Origin116
Parent """
        + BASE
        + """. Native STOP/CONTINUE/FOCUS gate trained on actual paired fixed-tail terminal utility; independent deeper roots and actual arena. Readout-only R versus raw U and exact early stop C versus R. REPORT116.json is numerical SSOT; actual results may be negative, and no promotion based on model weights or oracle alone. Root action focus is a two-step endpoint surrogate, not exact minimax gain. Price1/128 only on NN calls; CPU measured separately. No default changes, no P2 expansion, no N1 training.
""",
    )
    drift = md(
        "DRIFT116.md",
        """Original 15f3a198,3bcaa435,7241ad0c re-read and hashes matched. P1 active separate metacontroller now selects one of three computation actions based on observed state and actual terminal utility training; earlier frozen thesis says offline reference VOC not directly consumed; the runtime surrogate learned from continuation utility is distinct from oracle, not claim single-principle optimality. Original zero-tunable aspiration not established: ridge and cost price explicit experimental constants. P2 historical scoped success preserved and strong solver controls. P3 information/risk balance and joint feature diagnostic inspired by FEP/IIT, no literal biology or human signature proof. P4 physical NN receipts, CPU measured, no parallel cap. Earlier failure evidence preserved. Native subagents NOT_RUN; serial fallback. No full CI or GPU.
""",
    )
    nx = md(
        "NEXT116.md",
        """# Next cycle
Inspect actual dev/test and arena numerical SSOT, not a blind threshold sweep. If learned A aliases P or is inferior to strongest fixed comparator, retain safe exact readout/stop and nonmyopic focus component, separate lack of identifiable conditional utility from lack of oracle headroom. Expand actual conditional causal data using multiple frozen tail opponents, independent seeds and targeted uncertain deeper states; preserve heldout bank, do not train on it. Compare richer action set with fixed real NN/CPU frontier, e.g. short branch-local proof versus NN acquisition. If A shows positive controlled gain, preregister new independent validation at stronger evaluator regimes; N1 strong independent teacher training and evaluator-specific discrimination remain open. Do not confuse exact proof improvements with independent metacognition. Parallel ticket reservation separate. No automatic next loop.
""",
    )
    commit(
        "C10",
        "Close bounded causal controller cycle and preserve actual next work",
        [f, D / "REPORT116.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
