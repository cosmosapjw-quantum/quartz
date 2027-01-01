from checkpoint125 import *
import experiment125 as ex, panel125 as p, arena125 as arena, diagnostics125 as diag
import collections as C, statistics as st, random


def c07():
    assert git("log", "-1", "--format=%s").startswith("research(origin125 C06)")
    files = [
        D / x
        for x in (
            "PLAN125.json",
            "REACH125.json",
            "experiment125.py",
            "panel125.py",
            "math125.py",
            "arena125.py",
            "coding_end125.py",
            "diagnostics125.py",
            "behavior125.py",
        )
    ]
    files += [
        ROOT / x
        for x in (
            "src/mcts/prefix125.rs",
            "src/mcts/mod.rs",
            "src/mcts/reinvest114.rs",
            "scripts/p2/p2bench.py",
        )
    ]
    files += [ex.NEW]
    plan = read(D / "PLAN125.json")
    reach = read(D / "REACH125.json")
    for v in [*plan["models"].values(), *plan["panels"].values(), *reach.values()]:
        assert sha(v["path"]) == v["sha256"]
        files.append(Path(v["path"]))
    for v in reach.values():
        assert sha(v["source"]) == v["source_sha"]
        files.append(Path(v["source"]))
    write(
        D / "RUNFREEZE125.json",
        dict(
            files={str(f): sha(f) for f in files},
            scope="fixed candidate binary and panels, no training or tuning",
        ),
    )
    s = p.run("causaltest", ex.NEW)
    credit(
        "125:test:" + s["source_sha"],
        {
            a: s["pairs"][a + "__" + b]["mean"]
            for a, b in (("E", "W"), ("F", "E"), ("H", "W"))
        },
        16,
    )
    w = read(D / "MATHHARNESS125.json")
    w["seq125_proposal"]["test"] = s
    write(D / "MATHHARNESS125.json", w)
    f = md(
        "C07.md",
        """Independent16 reached roots, exact W/E/F prefix, action and proof paths; physical NN suffix checked; H uncertified comparison. All actual W/X terminal continuations and source parity. No fit or test tuning.""",
    )
    commit(
        "C07",
        "Execute independent actual paid-prefix and utility comparisons",
        [
            f,
            D / "RUNFREEZE125.json",
            D / "SUMMARY_CAUSALTEST125.json",
            D / "arena125.py",
            D / "coding_end125.py",
            D / "diagnostics125.py",
        ],
    )
    print("TEST125", json.dumps(s), flush=True)


def timing():
    import numpy as np, torch

    ex.prepare()
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(ex.NEW)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    names = ex.ARMS
    roots = read(D / "OPEN_CAUSALTEST125.json")["openings"][:8]
    sides = {a: ex.b.Side(ex.SPECS[a], "X1") for a in names}
    rows = []
    rng = random.Random(1258)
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
                p.common(dict(arms=out))
    finally:
        for s in sides.values():
            s.close()
    write(RUN / "TIMING125.json", rows)
    out = {}
    for a in names:
        zs = [r["receipt"] for r in rows if r["arm"] == a]
        ps = [q for z in zs for q in (ex.decision(z) or {}).get("proofs", [])]
        out[a] = dict(
            n=len(zs),
            nn=sum(z["rows"] for z in zs),
            visits=sum(z["it"] for z in zs),
            cpu_sum_ms=sum(z["srv_cpu_ms"] + z["py_cpu_ms"] for z in zs),
            wall_sum_ms=sum(z["wall_ms"] for z in zs),
            cpu_median_ms=st.median(z["srv_cpu_ms"] + z["py_cpu_ms"] for z in zs),
            proof_ms=sum(q["elapsed_ns"] / 1e6 for q in ps),
            queries=sum(q["work"]["queries"] for q in ps),
        )
    write(D / "TIMING125.json", out)
    print("TIMING125", json.dumps(out), flush=True)


def c08():
    for f, h in read(D / "RUNFREEZE125.json")["files"].items():
        assert sha(f) == h
    s = arena.run()
    transfer = {name: arena.run("transfer", name) for name in ("A1_11331", "C3L_11331")}
    write(D / "TRANSFER125.json", transfer)
    timing()
    dg = diag.run()
    print("DIAGNOSTICS125", json.dumps(dg), flush=True)
    # Mirror contrasts get cost-only credit, not fictitious win evidence.
    sig = {}
    for a, b in (("E", "W"), ("F", "E"), ("H", "W")):
        v = s[a + "__" + b]
        sig[a] = (
            0.05 * (1 - v["ec_ratio"])
            + 0.05 * (1 - v["cpu_ratio"])
            + (v["score"] - 0.5 if a == "H" else 0.0)
        )
    credit("125:arena:" + sha(D / "SUMMARY_ARENA125.json"), sig, 12)
    w = read(D / "MATHHARNESS125.json")
    w["seq125_proposal"]["separate_transfer"] = transfer
    write(D / "MATHHARNESS125.json", w)
    f = md(
        "C08.md",
        """96 actual EXIT1 paired games E/W,F/E,H/W,F/X;48 actual transfer games F/W,F/X on2 prior scratch evaluators; exact E/W,F/E,F/W mirrored path and proof equality, actual physical suffix savings. Randomized timing8x3x5. Cost-only mirror credit, H actual score and cost. X strength separate; no NI, no new evaluator fit.""",
    )
    commit(
        "C08",
        "Measure actual games and paid NN savings against exact and risky controls",
        [
            f,
            D / "SUMMARY_ARENA125.json",
            D / "TRANSFER125.json",
            D / "TIMING125.json",
            D / "DIAGNOSTICS125.json",
            *[D / ("SUMMARY_TRANSFER_" + k + "125.json") for k in transfer],
        ],
    )
    print("ARENA_RESULT125", json.dumps(s), flush=True)
    print("TRANSFER125", json.dumps(transfer), flush=True)


def c09():
    for split in ("causaldev", "causaltest"):
        f = D / ("SUMMARY_" + split.upper() + "125.json")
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
            + "125.json"
        )
        h = sha(f)
        arena.summarize(split, m)
        assert sha(f) == h
    for f, h in read(D / "RUNFREEZE125.json")["files"].items():
        assert sha(f) == h
    for f, h in read(D / "SOURCE125.json")["inputs"].items():
        assert sha(f) == h
    for f, h in read(D / "HISTORICAL125.json")["sources"].items():
        assert sha(f) == h
    assert git("rev-parse", "research/quartz-origin124-preservation-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE125.json")["p2"]
    )
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin125_target_20261202"),
        CARGO_PROFILE_RELEASE_LTO="thin",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_BUILD_JOBS="4",
    )
    tests = {}
    for name, pat in (
        ("PREFIX", "mcts::prefix125::tests"),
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
    with (RUN / "THEORY_RECHECK125.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "math125.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK125.json") == read(D / "THEORY_CHECK125.json")
    f = D / "DIAGNOSTICS125.json"
    h = sha(f)
    diag.run()
    assert sha(f) == h
    rows = read(RUN / "TIMING125.json")
    assert len(rows) == 120
    bank = {r["opening_id"]: r for r in read(D / "OPEN_CAUSALTEST125.json")["openings"]}
    for r in rows:
        b = [0] * 49
        for i, m in enumerate(bank[r["root"]]["moves"]):
            b[m] = 1 if i % 2 == 0 else -1
        ex.audit(r["receipt"], r["arm"])
        p.features(r["receipt"], b, 1, r["arm"])
    ct = C.Counter()
    for v in [
        *read(D / "SUMMARY_ARENA125.json").values(),
        *[v for m in read(D / "TRANSFER125.json").values() for v in m.values()],
    ]:
        ct["games"] += v["games"]
        for z in v["counts"].values():
            ct.update(z)
    assert ct["games"] == 144
    write(
        D / "AUDIT125.json",
        dict(
            arena_and_transfer=dict(ct),
            causal={s: p.verify(p.load(s), s) for s in ("causaldev", "causaltest")},
            timing_requests=len(rows),
            baseline_games=64,
            rust_tests=tests,
            theory_rechecked=True,
            source_unchanged=True,
            python_compile=True,
            scope="independent Python replay and actual matched mirror parity; focused Rust tests; no full CI/native subagent",
        ),
    )
    f = md(
        "C09.md",
        """Recompute actual root and game summaries byte-identically, actual purchase-time rank and proof replay, frozen input/binary hashes, mirror parity and all physical row accounting, timing receipt replay, finite theory rerun and focused Rust regression. No external reviewer/full CI/GPU.""",
    )
    commit(
        "C09",
        "Audit native paid-prefix correctness and actual cost",
        [f, D / "AUDIT125.json"],
    )
    print("AUDIT125", json.dumps(read(D / "AUDIT125.json")), flush=True)


def c10():
    rows = {
        s: read(D / ("SUMMARY_" + s.upper() + "125.json"))
        for s in ("causaldev", "causaltest", "arena")
    }
    write(
        D / "REPORT125.json",
        dict(
            summaries=rows,
            theory=read(D / "THEORY_CHECK125.json"),
            historical=read(D / "HISTORICAL125.json"),
            transfer=read(D / "TRANSFER125.json"),
            timing=read(D / "TIMING125.json"),
            diagnostics=read(D / "DIAGNOSTICS125.json"),
            audit=read(D / "AUDIT125.json"),
            scope="exact action-preserving W16 proof/NN reordering; finite actual work; H risky; no population NI",
        ),
    )
    f = md(
        "REPORT125.md",
        """# Origin125
Parent """
        + BASE
        + """. E waits for two stable proof ranks; F buys stable ranks individually; both defer exact proof overlay and stop only with fixed reference recommendation. H fixed8+proof is an uncertified comparator. Numerical SSOT REPORT125.json. Exact result concerns W's readout at fixed16 visits, not minimax optimality or universal P1. Same-model mirror paths are cost evidence, not independent strength proof. No default change or new evaluator training.
""",
    )
    drift = md(
        "DRIFT125.md",
        """Original Git blobs 15f3a198,3bcaa435,7241ad0c re-read and hashes matched. P1: exact no-change suffix certificate for fixed reference action, combines proof and visit-order information, not general expected posterior regret law. P2: measure actual NN calls, not visits, same evaluator and W reference, prior scoped P2 unchanged. P3: distinct GM-like controller orders proof before extra NN when justified, FEP risk/cost and IIT complementary evidence operational only; no literal Phi or human signature. P4: native serial implementation and actual full costs; early rank/move/overlay overhead measured, no zero-allocation claim. No new book pages claimed, inherited Wager fixed-policy causal and Polyanskiy-Wu action distortion. Native agents NOT_RUN serial fallback. No production promotion.
""",
    )
    nx = md(
        "NEXT125.md",
        """# Next cycle
Inspect REPORT125 and DIAGNOSTICS125. If exact early stop mainly removes free visits, do not inflate speed from visit savings or simply extend the horizon. Next separate paid vs free MCTS actions at the resident selection point: can deterministic terminal backups be contracted without changing selection or final reference readout, and can unnecessary physical NN requests be avoided with exact evaluator-input reuse across successive own turns? Use exact full input/model identity and matched physical rows, no history-blind key. Compare to same evaluator A1 and strong W/X; no altered baseline or default promotion. Use targeted actual complete paid-computation alternatives when exact equivalence fails; preserve rare-loss witness. Larger genuinely independent evaluator training and preregistered NI remain open. No automatic Origin126.
""",
    )
    commit(
        "C10",
        "Close exact paid-prefix study and hand off actual next research",
        [f, D / "REPORT125.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
