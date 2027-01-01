from checkpoint123 import *
import experiment123 as ex, panel123 as p, learn123 as learn, arena123 as arena, diagnostics123 as diag, telescope123 as tel, behavior123 as beh
import collections as C, statistics as st, random


def c07():
    assert git("log", "-1", "--format=%s").startswith("research(origin123 C06)")
    files = [
        D / x
        for x in (
            "PLAN123.json",
            "REACH123.json",
            "experiment123.py",
            "panel123.py",
            "math123.py",
            "arena123.py",
            "coding_end123.py",
            "diagnostics123.py",
            "learn123.py",
            "MODEL123.json",
            "telescope123.py",
            "behavior123.py",
        )
    ]
    files += [
        ROOT / x
        for x in (
            "src/mcts/dynamic123_table.rs",
            "src/mcts/adaptive117.rs",
            "scripts/p2/p2bench.py",
        )
    ]
    files += [ex.NEW, RUN / "mcts_demo123_panel"]
    plan = read(D / "PLAN123.json")
    reach = read(D / "REACH123.json")
    for v in [*plan["models"].values(), *plan["panels"].values(), *reach.values()]:
        assert sha(v["path"]) == v["sha256"]
        files.append(Path(v["path"]))
    for v in reach.values():
        assert sha(v["source"]) == v["source_sha"]
        files.append(Path(v["source"]))
    write(
        D / "RUNFREEZE123.json",
        dict(
            files={str(f): sha(f) for f in files},
            scope="fixed model C06; diagnostic telescope first8 sorted B/X black games fixed before heldout panel or arena outcomes",
        ),
    )
    s = p.run("causaltest", ex.NEW, ex.ARMS)
    m = read(D / "MODEL123.json")
    # B/H exact table alias; P/Q all stop aliases if second table all zero.
    # No repeated utility credit for behaviorally identical policies.
    for r in p.load("causaltest"):
        if m["first"][0] == m["first"][1]:
            assert p.prev.sem(r["arms"]["B"]) == p.prev.sem(r["arms"]["H"])
    credit(
        "123:test:" + s["source_sha"],
        {"B": min(s["pairs"]["B__" + b]["mean"] for b in "TXS")},
        24,
    )
    w = read(D / "MATHHARNESS123.json")
    w["seq123_proposal"]["test"] = s
    w["seq123_proposal"]["aliases"] = dict(
        BH=m["first"][0] == m["first"][1],
        P_R=not any(m["second"][0]),
        Q_V=not any(m["second"][1]),
    )
    write(D / "MATHHARNESS123.json", w)
    f = md(
        "C07.md",
        """Independent24 actually reached roots, complete fixed and learned native alternatives, same NN prefix and baseline T/X suffix; no refit. P/Q and B/H aliases explicitly verified when learned table degenerates. Credit B representative only, not duplicate aliases.""",
    )
    commit(
        "C07",
        "Execute frozen learned choices on independent reached-state panel",
        [
            f,
            D / "RUNFREEZE123.json",
            D / "SUMMARY_CAUSALTEST123.json",
            D / "arena123.py",
            D / "coding_end123.py",
            D / "diagnostics123.py",
            D / "telescope123.py",
        ],
    )
    print("TEST123", json.dumps(s), flush=True)


def timing():
    import numpy as np, torch

    ex.prepare()
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(ex.NEW)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    names = ex.ARMS
    roots = read(D / "OPEN_CAUSALTEST123.json")["openings"][:6]
    sides = {a: ex.b.Side(ex.SPECS[a], "X1") for a in names}
    rows = []
    rng = random.Random(1238)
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
    write(RUN / "TIMING123.json", rows)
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
    write(D / "TIMING123.json", out)
    print("TIMING123", json.dumps(out), flush=True)


def c08():
    for f, h in read(D / "RUNFREEZE123.json")["files"].items():
        assert sha(f) == h
    s = arena.run()
    m = read(D / "MODEL123.json")
    if m["first"][0] == m["first"][1]:
        for o in "TX":

            def sem(f):
                return sorted(
                    (
                        g["opening_id"],
                        g["x_black"],
                        g["x_score"],
                        [(z["best"], z["rows"], p.queries(z)) for z in g["moves"]],
                    )
                    for g in map(json.loads, f.open())
                )

            assert sem(RUN / "arena" / ("B__" + o + ".jsonl")) == sem(
                RUN / "arena" / ("H__" + o + ".jsonl")
            )
    signals = {}
    for k, v in s.items():
        a, b = k.split("__")
        if a == "H" and m["first"][0] == m["first"][1]:
            continue
        z = (
            (v["score"] - 0.5)
            + 0.05 * (1 - v["ec_ratio"])
            + 0.05 * (1 - v["cpu_ratio"])
        )
        signals[a] = min(signals.get(a, z), z)
    credit("123:arena:" + sha(D / "SUMMARY_ARENA123.json"), signals, 16)
    transfer = {name: arena.run("transfer", name) for name in ("A1_11331", "C3L_11331")}
    write(D / "TRANSFER123.json", transfer)
    timing()
    dg = diag.run()
    print("DIAGNOSTICS123", json.dumps(dg), flush=True)
    tt = tel.run()
    print("TELESCOPE123", json.dumps(tt), flush=True)
    w = read(D / "MATHHARNESS123.json")
    w["seq123_proposal"]["separate_transfer"] = transfer
    write(D / "MATHHARNESS123.json", w)
    f = md(
        "C08.md",
        """128 actual EXIT1 games B/H vs T/X; when identical alias, compare exact paths and count one utility evidence. 64 prior scratch transfer games H vs T/X. Same-root timing6x3x13. Empirical rate-distortion relaxation with KKT gap, known two-stage conditional logging DR, actual target occupancy telescoping on8 B/X games with real T continuations. No fit changes or NI.""",
    )
    commit(
        "C08",
        "Measure actual game policy, cost, information distortion and dynamic advantage",
        [
            f,
            D / "SUMMARY_ARENA123.json",
            D / "TRANSFER123.json",
            D / "TIMING123.json",
            D / "DIAGNOSTICS123.json",
            D / "TELESCOPE_SUMMARY123.json",
            *[D / ("SUMMARY_TRANSFER_" + k + "123.json") for k in transfer],
        ],
    )
    print("ARENA_RESULT123", json.dumps(s), flush=True)
    print("TRANSFER123", json.dumps(transfer), flush=True)


def c09():
    for split in ("causaldev", "causaltest"):
        f = D / ("SUMMARY_" + split.upper() + "123.json")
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
            + "123.json"
        )
        h = sha(f)
        arena.summarize(split, m)
        assert sha(f) == h
    for f, h in read(D / "RUNFREEZE123.json")["files"].items():
        assert sha(f) == h
    for f, h in read(D / "SOURCE123.json")["inputs"].items():
        assert sha(f) == h
    for name, v in read(D / "HISTORICAL123.json")["arena"].items():
        assert sha(RUN122 / "arena" / name) == v["sha"]
    m = learn.fit(p.load("causaldev"))
    assert json.loads(json.dumps(m)) == read(D / "MODEL123.json")
    assert learn.table(m) == (ROOT / "src/mcts/dynamic123_table.rs").read_text()
    assert git("rev-parse", "research/quartz-origin122-intervention-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE123.json")["p2"]
    )
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin123_target_20261202"),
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
    with (RUN / "THEORY_RECHECK123.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "math123.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK123.json") == read(D / "THEORY_CHECK123.json")
    f = D / "DIAGNOSTICS123.json"
    h = sha(f)
    diag.run()
    assert sha(f) == h
    f = D / "TELESCOPE_SUMMARY123.json"
    h = sha(f)
    tel.audit()
    assert sha(f) == h
    rows = read(RUN / "TIMING123.json")
    assert len(rows) == 234
    bank = {r["opening_id"]: r for r in read(D / "OPEN_CAUSALTEST123.json")["openings"]}
    for r in rows:
        b = [0] * 49
        for i, m in enumerate(bank[r["root"]]["moves"]):
            b[m] = 1 if i % 2 == 0 else -1
        ex.audit(r["receipt"], r["arm"])
        p.features(r["receipt"], b, 1, r["arm"])
    ct = C.Counter()
    for v in [
        *read(D / "SUMMARY_ARENA123.json").values(),
        *[v for m in read(D / "TRANSFER123.json").values() for v in m.values()],
    ]:
        ct["games"] += v["games"]
        for z in v["counts"].values():
            ct.update(z)
    assert ct["games"] == 192
    write(
        D / "AUDIT123.json",
        dict(
            arena_and_transfer=dict(ct),
            causal={s: p.verify(p.load(s), s) for s in ("causaldev", "causaltest")},
            timing_requests=len(rows),
            baseline_games=144,
            rust_tests=tests,
            theory_rechecked=True,
            model_rechecked=True,
            source_unchanged=True,
            python_compile=True,
            telescope=read(D / "TELESCOPE_SUMMARY123.json"),
            scope="independent Python proof replay, exact baseline suffix parity and focused Rust tests; no full CI/native subagent",
        ),
    )
    f = md(
        "C09.md",
        """Recompute actual summaries, model and native table, input/binary hashes, exact baseline suffix parity, full path/cost/legality replay and two-stage DR. Recheck actual target occupancy telescoping and empirical information relaxation, focused Rust regression. No full CI/GPU/external reviewer.""",
    )
    commit(
        "C09",
        "Audit native and causal results with exact independent replays",
        [f, D / "AUDIT123.json"],
    )
    print("AUDIT123", json.dumps(read(D / "AUDIT123.json")), flush=True)


def c10():
    rows = {
        s: read(D / ("SUMMARY_" + s.upper() + "123.json"))
        for s in ("causaldev", "causaltest", "arena")
    }
    write(
        D / "REPORT123.json",
        dict(
            summaries=rows,
            theory=read(D / "THEORY_CHECK123.json"),
            historical=read(D / "HISTORICAL123.json"),
            transfer=read(D / "TRANSFER123.json"),
            timing=read(D / "TIMING123.json"),
            diagnostics=read(D / "DIAGNOSTICS123.json"),
            telescope=read(D / "TELESCOPE_SUMMARY123.json"),
            audit=read(D / "AUDIT123.json"),
            model=read(D / "MODEL123.json"),
            books=read(D / "BOOKS123.json"),
            scope="reached-state baseline advantage and resident two-step native controller; finite exploratory scope, no P2 generalization",
        ),
    )
    f = md(
        "REPORT123.md",
        """# Origin123
Parent """
        + BASE
        + """. Actual T/X baseline games, reached state complete intervention panel with subsequent own T, both T/X opponents, all own NN and proof costs. New U/J and resident P/Q two-step choices; B/H first-stage table baseline fallback learned on disjoint families. REPORT123.json numerical SSOT. Learned second actions all STOP, B/H same T/S table: preserve degeneracy, no duplicate credit. Exact actual baseline suffix and target-occupancy telescoping; empirical partition and finite RD relaxation, sequential DR hypothetical known logger. No full game minimax or safety guarantee, no default change. Books source page identities preserved; PDFs not redistributed.
""",
    )
    drift = md(
        "DRIFT123.md",
        """Original Git blobs 15f3a198,3bcaa435,7241ad0c re-read hashes matched. P1 expected reduction in decision loss/cost studied via baseline-relative actual utility and finite dynamic identity; still not posterior simple regret or single universal law. P2 same B5 prefix and actual evaluator, prior scoped result untouched; no new NI. P3 separate controller reads actual first proof state and decides STOP/resume/switch; data selects STOP, not literal human GM or IIT Phi. P4 physical NN/proof count and CPU; actual future costs included. Wager dynamic policy and Polyanskiy-Wu finite distortion used. Native agents NOT_RUN, serial fallback. Learned constants not original zero-tunable guarantee.
""",
    )
    nx = md(
        "NEXT123.md",
        """# Next cycle
Read REPORT123 and TELESCOPE_SUMMARY123. If dynamic second action degenerates, do not tune test or merely extend 8-query sequence. Use actual target-occupancy negative advantage states and paired T/S differences to design decision-preserving proof truncation: sound certificate of readout invariance for bounded computation where possible, and uncertainty-aware baseline fallback when not. Target true outcome-sensitive certificate acquisition, equal realized NN and lower CPU, actual direct arena; preserve T/X and scoped P2. Use Wager g-formula and sequential DR only with known support; collect targeted new independent baseline/target occupancy trajectories, group by opening. Polyanskiy-Wu rate-distortion with actual decision loss and conditional information, use non-oracle features for compression; do not infer iid rate. Strong new evaluator training and prereg NI remain independent. No automatic Origin124.
""",
    )
    commit(
        "C10",
        "Close dynamic baseline-advantage study and preserve actual next work",
        [f, D / "REPORT123.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
