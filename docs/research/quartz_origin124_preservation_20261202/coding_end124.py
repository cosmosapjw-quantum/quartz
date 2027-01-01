from checkpoint124 import *
import experiment124 as ex, panel124 as p, arena124 as arena, diagnostics124 as diag
import collections as C, statistics as st, random


def credit_work(s, tag, n):
    m = s["means"]
    credit(
        tag + ":" + s["source_sha"],
        {
            a: 0.05 * (1 - m[a]["work_table_nodes"] / m[b]["work_table_nodes"])
            if m[b]["work_table_nodes"]
            else 0.0
            for a, b in (("W", "T"), ("K", "W"), ("I", "K"))
        },
        n,
    )


def c07():
    assert git("log", "-1", "--format=%s").startswith("research(origin124 C06)")
    files = [
        D / x
        for x in (
            "PLAN124.json",
            "REACH124.json",
            "experiment124.py",
            "panel124.py",
            "math124.py",
            "arena124.py",
            "coding_end124.py",
            "diagnostics124.py",
            "behavior124.py",
            "WITNESS_SUMMARY124.json",
        )
    ]
    files += [
        ROOT / x
        for x in (
            "src/mcts/proof111.rs",
            "src/mcts/adaptive117.rs",
            "scripts/p2/p2bench.py",
        )
    ]
    files += [ex.NEW]
    plan = read(D / "PLAN124.json")
    reach = read(D / "REACH124.json")
    for v in [*plan["models"].values(), *plan["panels"].values(), *reach.values()]:
        assert sha(v["path"]) == v["sha256"]
        files.append(Path(v["path"]))
    for v in reach.values():
        assert sha(v["source"]) == v["source_sha"]
        files.append(Path(v["source"]))
    write(
        D / "RUNFREEZE124.json",
        dict(
            files={str(f): sha(f) for f in files},
            scope="same final binary and fixed policies from C05, no fit/tuning before heldout",
        ),
    )
    s = p.run("causaltest", ex.NEW)
    credit_work(s, "124:test", 24)
    w = read(D / "MATHHARNESS124.json")
    w["seq124_proposal"]["test"] = s
    write(D / "MATHHARNESS124.json", w)
    f = md(
        "C07.md",
        """Independent24 actually reached roots, all5 fixed policies. Exact native T/W/K/I move and NN parity, W trace equality and K exact overlay equality, I independent guard and readout replay, same actual baseline T/X suffix. No learned changes. Credit incremental measured table work and distinct query savings, not repeated strength evidence.""",
    )
    commit(
        "C07",
        "Execute frozen native independent reached-state parity and costs",
        [
            f,
            D / "RUNFREEZE124.json",
            D / "SUMMARY_CAUSALTEST124.json",
            D / "arena124.py",
            D / "coding_end124.py",
            D / "diagnostics124.py",
        ],
    )
    print("TEST124", json.dumps(s), flush=True)


def timing():
    import numpy as np, torch

    ex.prepare()
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(ex.NEW)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    names = ex.ARMS
    roots = read(D / "OPEN_CAUSALTEST124.json")["openings"][:12]
    sides = {a: ex.b.Side(ex.SPECS[a], "X1") for a in names}
    rows = []
    rng = random.Random(1248)
    try:
        for q in roots:
            b = np.zeros(49, dtype=np.int8)
            for i, m in enumerate(q["moves"]):
                b[m] = 1 if i % 2 == 0 else -1
            for a, s in sides.items():
                s.move(b, 1)
            for rep in range(5):
                order = list(names)
                rng.shuffle(order)
                out = {}
                for a in order:
                    z = sides[a].move(b, 1)
                    ex.audit(z, a)
                    p.features(z, b, 1, a)
                    out[a] = z
                    rows.append(dict(root=q["opening_id"], rep=rep, arm=a, receipt=z))
                p.common(dict(arms=out))
    finally:
        for s in sides.values():
            s.close()
    write(RUN / "TIMING124.json", rows)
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
            work_table_nodes=sum(
                p.table_nodes(z)
                if a in "WKI"
                else p.full_table_nodes(z)
                if a == "T"
                else 0
                for z in zs
            ),
            guard_ms=sum(
                (ex.decision(z) or {}).get("guard_ns124", 0) / 1e6 for z in zs
            ),
        )
    write(D / "TIMING124.json", out)
    print("TIMING124", json.dumps(out), flush=True)


def c08():
    for f, h in read(D / "RUNFREEZE124.json")["files"].items():
        assert sha(f) == h
    s = arena.run()
    transfer = {name: arena.run("transfer", name) for name in ("A1_11331", "C3L_11331")}
    write(D / "TRANSFER124.json", transfer)
    timing()
    dg = diag.run()
    print("DIAGNOSTICS124", json.dumps(dg), flush=True)
    # All four core comparisons are action-preserving. Use direct incremental
    # CPU contrast rather than count nominal 50/50 mirrors as new win evidence.
    t = read(D / "TIMING124.json")
    credit(
        "124:timing:" + sha(D / "TIMING124.json"),
        {
            a: 0.05 * (1 - t[a]["proof_ms"] / t[b]["proof_ms"])
            + 0.05 * (1 - t[a]["cpu_sum_ms"] / t[b]["cpu_sum_ms"])
            for a, b in (("W", "T"), ("K", "W"), ("I", "K"))
        },
        12,
    )
    w = read(D / "MATHHARNESS124.json")
    w["seq124_proposal"]["separate_transfer"] = transfer
    write(D / "MATHHARNESS124.json", w)
    f = md(
        "C08.md",
        """128 actual EXIT1 paired games W/T,K/W,I/K,I/T, exact mirror paths verified,64 actual transfer games I/T and I/X on2 prior scratch evaluators. Randomized same-root timing12x5x5 requests, excluded warmup. Physical NN and proof work separated, measured CPU/proof-time credit only; no duplicate win credit from mirrors. No new evaluator fit or NI.""",
    )
    commit(
        "C08",
        "Measure exact mirror trajectories and actual runtime costs",
        [
            f,
            D / "SUMMARY_ARENA124.json",
            D / "TRANSFER124.json",
            D / "TIMING124.json",
            D / "DIAGNOSTICS124.json",
            *[D / ("SUMMARY_TRANSFER_" + k + "124.json") for k in transfer],
        ],
    )
    print("ARENA_RESULT124", json.dumps(s), flush=True)
    print("TRANSFER124", json.dumps(transfer), flush=True)


def c09():
    for split in ("causaldev", "causaltest"):
        f = D / ("SUMMARY_" + split.upper() + "124.json")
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
            + "124.json"
        )
        h = sha(f)
        arena.summarize(split, m)
        assert sha(f) == h
    for f, h in read(D / "RUNFREEZE124.json")["files"].items():
        assert sha(f) == h
    for f, h in read(D / "SOURCE124.json")["inputs"].items():
        assert sha(f) == h
    for f, h in read(D / "HISTORICAL124.json")["sources"].items():
        assert sha(f) == h
    assert git("rev-parse", "research/quartz-origin123-dynamic-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE124.json")["p2"]
    )
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin124_target_20261202"),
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
    with (RUN / "THEORY_RECHECK124.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "math124.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK124.json") == read(D / "THEORY_CHECK124.json")
    f = D / "DIAGNOSTICS124.json"
    h = sha(f)
    diag.run()
    assert sha(f) == h
    rows = read(RUN / "TIMING124.json")
    assert len(rows) == 300
    bank = {r["opening_id"]: r for r in read(D / "OPEN_CAUSALTEST124.json")["openings"]}
    for r in rows:
        b = [0] * 49
        for i, m in enumerate(bank[r["root"]]["moves"]):
            b[m] = 1 if i % 2 == 0 else -1
        ex.audit(r["receipt"], r["arm"])
        p.features(r["receipt"], b, 1, r["arm"])
    ct = C.Counter()
    for v in [
        *read(D / "SUMMARY_ARENA124.json").values(),
        *[v for m in read(D / "TRANSFER124.json").values() for v in m.values()],
    ]:
        ct["games"] += v["games"]
        for z in v["counts"].values():
            ct.update(z)
    assert ct["games"] == 192
    write(
        D / "AUDIT124.json",
        dict(
            arena_and_transfer=dict(ct),
            causal={s: p.verify(p.load(s), s) for s in ("causaldev", "causaltest")},
            timing_requests=len(rows),
            baseline_games=96,
            rust_tests=tests,
            theory_rechecked=True,
            source_unchanged=True,
            python_compile=True,
            scope="independent Python replay and actual mirror parity, focused Rust tests; no full CI/native subagent",
        ),
    )
    f = md(
        "C09.md",
        """Recompute actual root and game summaries and all mirror diagnostics, exact independent proof path, guard and recurrence counts; frozen source hashes; timing receipt legality and math rerun; focused Rust regressions. Work-table count measures recurrence node evaluations, not constant cost. No external reviewer/full CI/GPU.""",
    )
    commit(
        "C09",
        "Audit exact decision preservation, work recurrence and actual cost",
        [f, D / "AUDIT124.json"],
    )
    print("AUDIT124", json.dumps(read(D / "AUDIT124.json")), flush=True)


def c10():
    rows = {
        s: read(D / ("SUMMARY_" + s.upper() + "124.json"))
        for s in ("causaldev", "causaltest", "arena")
    }
    write(
        D / "REPORT124.json",
        dict(
            summaries=rows,
            theory=read(D / "THEORY_CHECK124.json"),
            historical=read(D / "HISTORICAL124.json"),
            witness=read(D / "WITNESS_SUMMARY124.json"),
            transfer=read(D / "TRANSFER124.json"),
            timing=read(D / "TIMING124.json"),
            diagnostics=read(D / "DIAGNOSTICS124.json"),
            audit=read(D / "AUDIT124.json"),
            scope="exact action-preserving fixed T refinement; finite actual work and runtime measurements, no population P2 generalization",
        ),
    )
    f = md(
        "REPORT124.md",
        """# Origin124
Parent """
        + BASE
        + """. W incremental exact obligation table, K budget-aware no-certificate cut, I all-completion readout guard. W same full T path, K same exact terminal branch result, I final move/physical NN preserved even if some exact overlays differ. Root proof cap64 per branch, fixed16/48 slices. Query lower bounds on current exposed disjoint path tree only, not physical DAG cost. REPORT124.json numerical SSOT. Historical negative-advantage witness preserved. All actual same-model mirrors are semantic comparisons, not independent NI evidence. No default change or new evaluator training.
""",
    )
    drift = md(
        "DRIFT124.md",
        """Original Git blobs 15f3a198,3bcaa435,7241ad0c re-read and hashes matched. P1 zero decision-distortion proof for computation with invariant exact readout; finite T contract, not general posterior regret or optimal solver. P2 same B5 prefix and T decision, actual physical NN equal, work table and logical proof reductions distinct from CPU and prior scoped P2. P3 separate metacontroller eliminates decision-irrelevant calculation, tests jointly possible outcome pairs and early-win logic (FEP/IIT inspired, no literal Phi or human signature). P4 incremental recurrence on ancestor dependencies, no table heap allocation within new run124, other frontier allocations remain. No learned extra thresholds, retain original slice/cap. Wager/Polyanskiy-Wu anchors inherited, no new book pages claimed. Native agents NOT_RUN, serial fallback.
""",
    )
    nx = md(
        "NEXT124.md",
        """# Next cycle
Read REPORT124.json and DIAGNOSTICS124.json. If K rarely/never cuts, retain theorem but do not repeatedly test same cap. W exact incremental recurrence is reusable; if proof-only speedup does not affect total CPU, target NN inference cost rather than more proof bookkeeping. Next derive tighter goal-conditional attainable-outcome sets or exact readout-sensitive local oracle (own/opp immediate threats and mandatory blocks), compare expensive guard cost against actual saved work. More importantly, return to P1/P2: adaptive resident NN acquisition under exact recommendation prefix certificate (Origin110), same physical evaluator, paid NN vs proof alternatives and matched realized budget; collect independent adequately trained evaluators and preregister real NI. Reuse Origin123 actual rare-loss witness as regression not new evidence. Keep T/X and scoped P2, no automatic Origin125.
""",
    )
    commit(
        "C10",
        "Close exact preservation and incremental proof study",
        [f, D / "REPORT124.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
