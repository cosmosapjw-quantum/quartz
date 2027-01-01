from checkpoint118 import *
import experiment118 as ex, tail118 as tail, arena118 as arena
import collections as C, statistics as st, random


def c07():
    assert git("log", "-1", "--format=%s").startswith("research(origin118 C06)")
    fs = [
        D / "PLAN118.json",
        D / "experiment118.py",
        D / "tail118.py",
        D / "math118.py",
        D / "arena118.py",
        D / "coding_end118.py",
        ROOT / "src/mcts/adaptive117.rs",
        ROOT / "src/mcts/proof111.rs",
        ROOT / "scripts/p2/p2bench.py",
        ex.NEW,
    ]
    p = read(D / "PLAN118.json")
    for v in p["models"].values():
        assert sha(v["path"]) == v["sha256"]
        fs.append(Path(v["path"]))
    for v in p["panels"].values():
        assert sha(v["path"]) == v["sha256"]
        fs.append(Path(v["path"]))
    write(
        D / "RUNFREEZE118.json",
        dict(
            files={str(f): sha(f) for f in fs},
            scope="fixed policies and binary from C05, reference counter correction C06, no fit; freeze before test",
        ),
    )
    s = tail.run("causaltest")
    w = read(D / "MATHHARNESS118.json")
    w["seq118_proposal"]["test"] = s
    write(D / "MATHHARNESS118.json", w)
    credit(
        "118:test:" + s["source_sha"],
        {a: s["pairs"][a + "__B"]["mean"] for a in "VRX"},
        24,
    )
    f = md(
        "C07.md",
        """Independent 24 depth-stratified roots, five native policies, actual identical 16-visit NN prefix, independently replay every branch proof including query and forced-skip counts. Two actual fixed opponent tails averaged per root, same-action tails shared. Fixed cost price and zero-proof-price sensitivity. No data-dependent algorithm changes. Matched upper query cap, not equal actual CPU.""",
    )
    commit(
        "C07",
        "Execute held-out polarity choices and actual terminal utilities",
        [
            f,
            D / "RUNFREEZE118.json",
            D / "SUMMARY_CAUSALTEST118.json",
            D / "arena118.py",
            D / "coding_end118.py",
        ],
    )
    print("TEST118", json.dumps(s), flush=True)


def timing():
    import numpy as np, torch

    ex.prepare()
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(ex.NEW)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    arms = ex.ARMS
    roots = read(D / "OPEN_CAUSALTEST118.json")["openings"][:6]
    sides = {a: ex.b.Side(ex.SPECS[a], "X1") for a in arms}
    rows = []
    rng = random.Random(1188)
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
    write(RUN / "TIMING118.json", rows)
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
    write(D / "TIMING118.json", out)
    print("TIMING118", json.dumps(out), flush=True)


def c08():
    for p, h in read(D / "RUNFREEZE118.json")["files"].items():
        assert sha(p) == h
    s = arena.run()
    signals = {}
    for k, v in s.items():
        a, b = k.split("__")
        if b != "B":
            continue
        signals[a] = (
            (v["score"] - 0.5)
            + 0.05 * (1 - v["ec_ratio"])
            + 0.05 * (1 - v["cpu_ratio"])
        )
    credit("118:arena:" + sha(D / "SUMMARY_ARENA118.json"), signals, 16)
    transfer = {}
    for name in ("A1_11331", "C3L_11331"):
        transfer[name] = arena.run("transfer", name)
    write(D / "TRANSFER118.json", transfer)
    timing()
    w = read(D / "MATHHARNESS118.json")
    w["seq118_proposal"]["separate_transfer"] = transfer
    write(D / "MATHHARNESS118.json", w)
    f = md(
        "C08.md",
        """128 actual EXIT1 paired games on16 fresh starts, four contrasts V/B,R/B,X/B,X/P. 64 additional paired games on8 separate starts using two frozen prior scratch evaluator models, X/B and X/P; not new training or independent evaluator population. Same B5 prefix, actual NN and CPU. Repeat same-root timing 6 roots x3 reps x5 policies, identical NN/visits, randomized order, warmup excluded, actual proof ns and window work separated. No equal realized CPU or NI claim. Proposal credit from core arena only; distinct scratch regime retained separately.""",
    )
    commit(
        "C08",
        "Execute native arena, evaluator transfer and matched-root timing",
        [
            f,
            D / "SUMMARY_ARENA118.json",
            D / "TRANSFER118.json",
            D / "TIMING118.json",
            *[D / ("SUMMARY_TRANSFER_" + k + "118.json") for k in transfer],
        ],
    )
    print("ARENA_RESULT118", json.dumps(s), flush=True)
    print("TRANSFER118", json.dumps(transfer), flush=True)


def c09():
    for s in ("causaldev", "causaltest"):
        f = D / ("SUMMARY_" + s.upper() + "118.json")
        h = sha(f)
        tail.summarize(s)
        assert sha(f) == h
    for s, m in (("arena", "X1"), ("transfer", "A1_11331"), ("transfer", "C3L_11331")):
        f = D / (
            "SUMMARY_" + s.upper() + ("_" + m if s == "transfer" else "") + "118.json"
        )
        h = sha(f)
        arena.summarize(s, m)
        assert sha(f) == h
    for p, h in read(D / "RUNFREEZE118.json")["files"].items():
        assert sha(p) == h
    for p, h in read(D / "SOURCE118.json")["inputs"].items():
        assert sha(p) == h
    for p, h in read(D / "HISTORICAL118.json")["sources"].items():
        assert sha(p) == h
    assert git("rev-parse", "research/quartz-origin117-proof-choice-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE118.json")["p2"]
    )
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin118_target_20261202"),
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
    with (RUN / "THEORY_RECHECK118.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "math118.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK118.json") == read(D / "THEORY_CHECK118.json")
    rows = read(RUN / "TIMING118.json")
    assert len(rows) == 90
    bank = {r["opening_id"]: r for r in read(D / "OPEN_CAUSALTEST118.json")["openings"]}
    for r in rows:
        b = [0] * 49
        for i, m in enumerate(bank[r["root"]]["moves"]):
            b[m] = 1 if i % 2 == 0 else -1
        ex.audit(r["receipt"], r["arm"])
        tail.features(r["receipt"], b, 1)
    ct = C.Counter()
    for v in [
        *read(D / "SUMMARY_ARENA118.json").values(),
        *[v for m in read(D / "TRANSFER118.json").values() for v in m.values()],
    ]:
        ct["games"] += v["games"]
        for z in v["counts"].values():
            ct.update(z)
    assert ct["games"] == 192
    write(
        D / "AUDIT118.json",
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
        """Recompute raw summaries for all paired roots and games, verify native proof goal/value/query/forced-skip counts with independent Python reference and root overlay, strict legal alternating terminal play and physical NN. Recheck timing receipts, previous sources and model identities, fixed binary, Rust focused regression and exact small-game theory. Reference bookkeeping defect corrected C06 and original R08 work preserved, no certificate count change. No full CI/GPU.""",
    )
    commit(
        "C09",
        "Audit actual proof and NN paths and verify regression evidence",
        [f, D / "AUDIT118.json"],
    )
    print("AUDIT118", json.dumps(read(D / "AUDIT118.json")), flush=True)


def c10():
    rows = {
        s: read(D / ("SUMMARY_" + s.upper() + "118.json"))
        for s in ("causaldev", "causaltest", "arena")
    }
    write(
        D / "REPORT118.json",
        dict(
            summaries=rows,
            theory=read(D / "THEORY_CHECK118.json"),
            historical=read(D / "HISTORICAL_CORRECTED118.json"),
            transfer=read(D / "TRANSFER118.json"),
            timing=read(D / "TIMING118.json"),
            audit=read(D / "AUDIT118.json"),
            scope="native directional exact local proof; exploratory same evaluator and prior scratch transfer; no P2 generalization",
        ),
    )
    f = md(
        "REPORT118.md",
        """# Origin118
Parent """
        + BASE
        + """. Exact unique forced-reply contraction, directional OR/AND goal predicate, incremental class sharing, reuse previously unknown leaf without requery; V/R/X vs P/B common prefix. REPORT118.json numerical SSOT. Refutation and verification are distinct computation actions, not new optimality claim. Same NN prefix and query upper cap, actual cost and decision payoff separated. No training or default promotion, no P2 extension. Historical reference work accounting corrected, no value/query changes. Two scratch transfer evaluators are weak prior models, not new independent training.
""",
    )
    drift = md(
        "DRIFT118.md",
        """Original historical blobs 15f3a198,3bcaa435,7241ad0c read and SHA256 matched. P1: directional proof actions reduce exact decision uncertainty with resource cap, actual terminal utility tested, not proof of single principle; caps, depth and order chosen as explicit hypotheses. P2 frozen scoped historical success unchanged, same evaluator and common B5/readout. P3 GM-like verification and active refutation as separate computation purposes, FEP/IIT-inspired cost/information distinction, no human signature/biological equivalence. P4 actual physical NN, proof work, CPU; no equal realized CPU claim or GPU. Prior causal failures retained, tempered proposal masses not performance probabilities. Native subagent NOT_RUN, serial fallback. No default change.
""",
    )
    nx = md(
        "NEXT118.md",
        """# Next executable cycle
Inspect REPORT118 actual sign coverage, decision changes and cost. Compare directional proof to same-depth/order sign-agnostic kernel before attributing benefit to polarity alone. Target the actual incumbent rather than blindly verifying/refuting two top moves; use exact lower/upper root decision intervals, cheap structural refutation opportunities and actual branch-local labels. Test progressive allocation of proof queries with a common budget and retained proof frontier, so failed proof does not restart computation. Retain forced reply contraction and incremental class sharing if actual semantic/cost evidence supports them. If fixed mixed X is inferior to P/B, do not force learned adaptation; use actual multi-opponent/model paired evidence to identify where refutation or verification changes outcome. Strong N1 independent trained models and preregistered per-evaluator NI remain open; same realized CPU and parallel cap require separate work. Preserve all frozen test banks and old P2. No automatic next cycle.
""",
    )
    commit(
        "C10",
        "Close polarity-proof study and preserve bounded next work",
        [f, D / "REPORT118.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
