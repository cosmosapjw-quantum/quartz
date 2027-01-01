from checkpoint114 import *
import experiment114 as ex
import collections as C, random, statistics as st, math


def c07():
    ex.run("arena")
    rows = ex.summarize("arena")
    signals = {}
    for v in rows.values():
        if v["restarts"] or v["y"] not in ("Q32", "B64"):
            continue
        x = v["x"][0]
        z = (
            (v["score"] - 0.5)
            + 0.05 * (1 - v["ec_ratio"])
            + 0.05 * (1 - v["cpu_ratio"])
        )
        signals[x] = min(signals.get(x, z), z)
    credit("114:arena:" + sha(D / "SUMMARY_ARENA114.json"), signals, 24)
    f = md(
        "C07.md",
        """Independent frozen EXIT1 24-family panel, six paired contrasts, 288 games. V32/AV32 compares same hard NN cap with/without proof kernel and existing root certificates; K32/Q32 and H32/Q32 isolate root allocation under shared backend/readout; V16/B32, V32/B64, V64/B128 compare resource contract against legacy visit-cap controls, NOT exact realized-cost matching. No NI claim or post-outcome selection. All costs and hard-cap receipts rechecked. Active control alternatives receive proposal credit from actual outcomes only.""",
    )
    commit(
        "C07",
        "Execute prospective native budget panel and update policy evidence",
        [f, D / "SUMMARY_ARENA114.json", D / "coding_end114.py"],
    )
    print(
        "ARENA_RESULTS",
        json.dumps(
            {
                k: {
                    i: v[i]
                    for i in ("games", "score", "ec_ratio", "cpu_ratio", "restarts")
                }
                for k, v in rows.items()
            }
        ),
        flush=True,
    )


def matched_roots():
    import numpy as np, torch

    ex.prepare()
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(ex.NEW)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    names = (
        "V16",
        "V32",
        "V64",
        "Q32",
        "J32",
        "K32",
        "H32",
        "AV32",
        "B32",
        "B64",
        "B128",
    )
    roots = read(D / "OPEN_ARENA114.json")["openings"][:12]
    sides = {s: ex.b.Side(ex.SPECS[s], "X1") for s in names}
    out = []
    rng = random.Random(1148)
    try:
        # Warmup excluded, use all first 12 fixed roots, no outcome-based selection.
        for q in roots:
            b = np.zeros(49, dtype=np.int8)
            for i, m in enumerate(q["moves"]):
                b[m] = 1 if i % 2 == 0 else -1
            order = list(names)
            rng.shuffle(order)
            obs = {}
            for s in order:
                z = sides[s].move(b, 1)
                assert z["ec"] == z["rows"] and b[z["best"]] == 0
                ex.audit_receipt(z, s)
                obs[s] = z
            out.append(dict(opening=q, arms=obs))
    finally:
        for s in sides.values():
            s.close()
    write(RUN / "ROOT_MATCH114.json", out)
    sm = {}
    for a, b in (
        ("V32", "AV32"),
        ("V16", "B32"),
        ("V32", "B64"),
        ("V64", "B128"),
        ("K32", "Q32"),
        ("J32", "Q32"),
        ("H32", "Q32"),
        ("K32", "J32"),
    ):
        pairs = [(q["arms"][a], q["arms"][b]) for q in out]
        cs = {
            s: dict(
                rows=sum(z["ec"] for z in t),
                visits=sum(z["it"] for z in t),
                cpu_ms=sum(z["srv_cpu_ms"] + z["py_cpu_ms"] for z in t),
                wall_ms=sum(z["wall_ms"] for z in t),
            )
            for s, t in ((a, [x for x, y in pairs]), (b, [y for x, y in pairs]))
        }
        sm[a + "__" + b] = dict(
            n=len(pairs),
            move_changes=sum(x["best"] != y["best"] for x, y in pairs),
            counts=cs,
            nn_delta=cs[a]["rows"] - cs[b]["rows"],
            visit_delta=cs[a]["visits"] - cs[b]["visits"],
        )
    write(
        D / "ROOT_MATCH114.json",
        dict(
            contrasts=sm,
            raw_sha=sha(RUN / "ROOT_MATCH114.json"),
            scope="actual same-root exploratory requests, first 12 frozen arena starts, no continuation payoff label; timing shared host, one repeat",
        ),
    )
    print("ROOT_MATCH", json.dumps(sm), flush=True)


def calibrate():
    # Unique canonical board per policy per split. All within-search backups
    # retained, so these are descriptive conditional predictions, not iid tests.
    def data(paths, exclude):
        out = []
        seen = set()
        searches = 0
        for f in paths:
            for l in f.open():
                g = json.loads(l)
                board = [0] * 49
                pl = 1
                for m in map(int, g["opening_id"].split("_")[1:]):
                    board[m] = pl
                    pl = -pl
                for z in g["moves"]:
                    spec = g["x"] if z["side"] == "X" else g["y"]
                    r = (z.get("meta") or {}).get("reinvest114")
                    key = (
                        ex.b.canonical(
                            [i for i, v in enumerate(board) if v == pl],
                            [i for i, v in enumerate(board) if v == -pl],
                        ),
                        spec,
                    )
                    if r and r["steps"] and key not in seen and key not in exclude:
                        seen.add(key)
                        searches += 1
                        for t in r["steps"]:
                            if not t["exact"]:
                                out.append(
                                    dict(
                                        q=t["q"],
                                        y=t["reward"],
                                        cost=t["cost_est"],
                                        nn=t["nn"],
                                        kg=int(t["kg"] > 1e-12),
                                        info=int(t["info"] > 0.005),
                                        price=int(t["cost_est"] > 0.5),
                                        flip=int(
                                            t["recommend_before"]
                                            != t["recommend_after"]
                                        ),
                                        forced=t["forced"],
                                        mode=r["mode"],
                                    )
                                )
                    board[z["best"]] = pl
                    pl = -pl
        return out, seen, searches

    tr, seen, ntr = data(sorted((RUN / "dev").glob("*.jsonl")), set())
    te, _, nte = data(sorted((RUN / "arena").glob("*.jsonl")), seen)
    assert tr and te
    mean = sum(x["y"] for x in tr) / len(tr)
    cost = sum(x["nn"] for x in tr) / len(tr)

    def mse(key, target, default=None):
        return sum(
            ((x[key] if default is None else default) - x[target]) ** 2 for x in te
        ) / len(te)

    # Compare prediction of actual recommendation change, not minimax value.
    fits = {}
    for name, fields in [
        ("global", ()),
        ("kg", ("kg",)),
        ("info", ("info",)),
        ("cost", ("price",)),
        ("joint", ("kg", "info", "price")),
    ]:
        c = C.defaultdict(lambda: [1, 1])
        for x in tr:
            c[tuple(x[k] for k in fields)][x["flip"]] += 1
        ps = [
            c[tuple(x[k] for k in fields)][1] / sum(c[tuple(x[k] for k in fields)])
            for x in te
        ]
        fits[name] = dict(
            brier=sum((p - x["flip"]) ** 2 for p, x in zip(ps, te)) / len(te),
            logloss=-sum(math.log(p if x["flip"] else 1 - p) for p, x in zip(ps, te))
            / len(te),
        )
    by = {}
    for mode in range(1, 6):
        xs = [x for x in te if x["mode"] == mode]
        if xs:
            by[str(mode)] = dict(
                steps=len(xs),
                forced=sum(x["forced"] for x in xs),
                paid=sum(x["nn"] for x in xs),
                flips=sum(x["flip"] for x in xs),
                kg_positive=sum(x["kg"] for x in xs),
            )
    out = dict(
        train_searches=ntr,
        test_searches=nte,
        train_steps=len(tr),
        test_steps=len(te),
        test_flips=sum(x["flip"] for x in te),
        reward_mse=dict(
            endpoint=mse("q", "y"),
            zero=mse("q", "y", 0.0),
            train_mean=mse("q", "y", mean),
        ),
        cost_brier=dict(smoothed=mse("cost", "nn"), train_mean=mse("cost", "nn", cost)),
        flip_predictors=fits,
        by_mode=by,
        scope="observed chosen unknown-arm backups only, D4 board-policy dedup, within-tree dependence, no unobserved counterfactual or biological IIT/FEP claim",
    )
    write(D / "COGNITIVE114.json", out)
    print("COGNITIVE", json.dumps(out), flush=True)


def c08():
    matched_roots()
    calibrate()
    p = read(D / "PLAN114.json")
    models = {}
    for name in p["models"]:
        if name == "X1":
            continue
        ex.run("transfer", name)
        models[name] = ex.summarize("transfer", name)
        print(
            "TRANSFER114",
            name,
            json.dumps(
                {
                    k: {i: v[i] for i in ("games", "score", "ec_ratio", "cpu_ratio")}
                    for k, v in models[name].items()
                }
            ),
            flush=True,
        )
    write(D / "TRANSFER114.json", models)
    w = read(D / "MATHHARNESS114.json")
    w["seq114_proposal"]["separate_transfer"] = models
    write(D / "MATHHARNESS114.json", w)
    f = md(
        "C08.md",
        """Actual matched-root panel on first 12 frozen arena starts, 11 arms, same evaluator. Compare realized NN, visits, CPU and choice changes, not continuation payoff. Train historical-dev and test fresh-arena conditional reward/cost/decision-change predictors with canonical board-policy dedup; compare information, KG and joint signals descriptively, no hidden oracle. Four frozen Origin113 scratch evaluators tested on 12 fresh families with K/Q and V/AV, both colors, 192 actual games. No new training and no independent evaluator-population claim. Transfer kept as separate regime, not added to EXIT1 proposal score.""",
    )
    commit(
        "C08",
        "Measure matched root cost and prediction, test four frozen evaluator regimes",
        [
            f,
            D / "ROOT_MATCH114.json",
            D / "COGNITIVE114.json",
            D / "TRANSFER114.json",
            *[D / ("SUMMARY_TRANSFER_" + k + "114.json") for k in models],
        ],
    )


def verify_exact():
    sys.path.insert(0, str(ROOT / "docs/research/quartz_origin111_proof_20261202"))
    sys.path.insert(
        0, str(ROOT / "docs/research/quartz_origin112_incremental_20261202")
    )
    from proof_math111 import terminal
    from delta112 import dec

    full = (1 << 49) - 1
    ct = C.Counter()
    p = read(D / "PLAN114.json")
    mode = {
        "AV32": 1,
        "V16": 1,
        "V32": 1,
        "V64": 1,
        "Q32": 2,
        "J32": 3,
        "K32": 4,
        "H32": 5,
    }
    for split in ("dev", "arena", "transfer"):
        for f in sorted((RUN / split).glob("*.jsonl")):
            for l in f.open():
                g = json.loads(l)
                board = [0] * 49
                pl = 1
                ct["games"] += 1
                aliases = {
                    s: next(k for k, v in ex.SPECS.items() if v == g[s.lower()])
                    for s in ("X", "Y")
                }
                for mv in map(int, g["opening_id"].split("_")[1:]):
                    board[mv] = pl
                    pl = -pl
                for z in g["moves"]:
                    alias = aliases[z["side"]]
                    r = ex.audit_receipt(z, alias)
                    ct["moves"] += 1
                    ct["rows"] += z["rows"]
                    assert not z.get("server_restart")
                    if alias in ex.BUDGET:
                        ct["budget_requests"] += 1
                    if r:
                        assert r["mode"] == mode[alias]
                        ct["native_receipts"] += 1
                        ct[r["reason"]] += 1
                        if r["reason"] == "nn_cap":
                            assert r["paid"] == r["cap"]
                        if r["reason"] == "visit_cap":
                            assert r["visits"] == r["visit_cap"]
                        if r["reason"] in ("exact_win", "all_exact"):
                            a = sum(1 << i for i, v in enumerate(board) if v == pl)
                            b = sum(1 << i for i, v in enumerate(board) if v == -pl)

                            def child(m):
                                aa, bb = b, a | (1 << m)
                                v = terminal(aa, bb, 7, 4)
                                if v is None and alias != "AV32":
                                    v = dec(aa, bb, 7, 4, 49)[0]
                                return None if v is None else -v

                            v = child(z["best"])
                            if r["reason"] == "exact_win":
                                assert v == 1, (alias, board, z["best"], v)
                            else:
                                vs = [child(m) for m in range(49) if not board[m]]
                                assert all(v is not None for v in vs) and v == max(vs)
                            ct["exact_stop_independent_checks"] += 1
                        prior = {}
                        paid = {}
                        for t in r["steps"]:
                            i = t["arm"]
                            n, w = prior.get(i, (0, 0.0))
                            assert n == t["n_before"] and abs(w - t["w_before"]) < 1e-8
                            c = paid.get(i, 0)
                            assert abs(t["cost_est"] - (c + 1) / (n + 2)) < 1e-12
                            if not t["exact"]:
                                assert (
                                    abs(t["q"] - max(-1.0, min(1.0, w / (n + 2))))
                                    < 1e-12
                                )
                            else:
                                assert abs(t["reward"] - t["q"]) < 1e-8
                            expected = {
                                1: 0.0,
                                2: 0.0,
                                3: t["kg"],
                                4: t["kg"] / (0.125 + t["cost_est"]),
                                5: t["info"] / (0.125 + t["cost_est"]),
                            }[r["mode"]]
                            assert abs(expected - t["score"]) < 1e-12
                            if t["forced"]:
                                assert not t["exact"] and i < t["visible"]
                            prior[i] = (t["n_after"], t["w_after"])
                            paid[i] = c + t["nn"]
                            ct["backup_steps"] += 1
                            ct["paid_steps"] += t["nn"]
                            ct["forced_steps"] += t["forced"]
                    elif alias in ex.BUDGET:
                        ct["pre_root_certs"] += 1
                    board[z["best"]] = pl
                    pl = -pl
    assert ct["games"] == 624
    return dict(ct)


def c09():
    for split in ("dev", "arena"):
        f = D / ("SUMMARY_" + split.upper() + "114.json")
        h = sha(f)
        ex.summarize(split)
        assert sha(f) == h
    for name in read(D / "PLAN114.json")["models"]:
        if name == "X1":
            continue
        f = D / ("SUMMARY_TRANSFER_" + name + "114.json")
        h = sha(f)
        ex.summarize("transfer", name)
        assert sha(f) == h
    ex.check("RUNFREEZE114.json")
    env = os.environ.copy()
    env.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin114_target_20261202"),
        CARGO_PROFILE_RELEASE_LTO="thin",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_BUILD_JOBS="4",
    )
    for name, test in (
        ("REINVESTREG114", "mcts::reinvest114::tests"),
        ("PROOFREG114", "mcts::proof111::tests"),
        ("METAREG114", "mcts::meta::tests"),
        ("SELECTREG114", "mcts::select::tests"),
    ):
        with (RUN / (name + ".log")).open("w") as o:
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
                env=env,
                stdout=o,
                stderr=subprocess.STDOUT,
            )
        assert r.returncode == 0, (RUN / (name + ".log")).read_text()[-3000:]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "py_compile",
            *[str(p) for p in D.glob("*.py")],
            str(ROOT / "scripts/p2/p2bench.py"),
        ],
        check=True,
    )
    with (RUN / "THEORY_RECHECK114.json").open("w") as o:
        subprocess.run(
            [sys.executable, str(D / "reinvest114.py")], check=True, stdout=o
        )
    assert read(RUN / "THEORY_RECHECK114.json") == read(D / "THEORY_CHECK114.json")
    for p, h in read(D / "SOURCE114.json")["inputs"].items():
        assert sha(p) == h, p
    for p, h in read(D / "HISTORICAL114.json")["sources"].items():
        assert sha(p) == h
    assert git("rev-parse", "research/quartz-origin113-sibling-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE114.json")["p2"]
    )
    ct = verify_exact()
    write(
        D / "AUDIT114.json",
        dict(
            counts=ct,
            theory_rechecked=True,
            python_compile=True,
            rust_tests={
                n: (RUN / (n + ".log")).read_text().splitlines()[-2:]
                for n in ("REINVESTREG114", "PROOFREG114", "METAREG114", "SELECTREG114")
            },
            source_unchanged=True,
            scope="actual raw replay and independent root proof recomputation; no fresh native subagent/full CI, no counterfactual claim",
        ),
    )
    f = md(
        "C09.md",
        """Recompute all core/transfer summary bytes, replay legal moves, outcomes and physical NN, reconstruct per-arm n/w/cost transitions and cap stops. Independently recompute actual root exact stop using prior Python proof math (not Rust receipt), terminal sign, all-legal completeness. Focused Rust reinvest/proof/meta/select regression and rational enumeration, source identity. Exact model boundary: root values are endpoint surrogates, not calibrated iid posterior; choice before/after may change for materialization; only observed actions, no causal labels. No default changes; receipt allocs and CPU overhead included.""",
    )
    commit(
        "C09",
        "Audit actual resource paths, exact root proofs and existing regressions",
        [f, D / "AUDIT114.json"],
    )
    print("AUDIT", json.dumps(read(D / "AUDIT114.json")), flush=True)


def c10():
    rows = {
        s: read(D / ("SUMMARY_" + s.upper() + "114.json")) for s in ("dev", "arena")
    }
    write(
        D / "REPORT114.json",
        dict(
            comparisons=rows,
            theory=read(D / "THEORY_CHECK114.json"),
            historical=read(D / "HISTORICAL114.json"),
            roots=read(D / "ROOT_MATCH114.json"),
            cognition=read(D / "COGNITIVE114.json"),
            transfer=read(D / "TRANSFER114.json"),
            audit=read(D / "AUDIT114.json"),
            scope="native serial NN-budget reinvestment, exact solver readout and active acquisition, exploratory; no P2 extension/NI or new evaluator training",
        ),
    )
    f = md(
        "REPORT114.md",
        """# Origin114
Parent """
        + BASE
        + """. Hard NN upper cap including initial root and visit safety cap4B, resident native root controller, B5 frozen common backend. V/Q readout and J/K/H allocations, A1V no proof, legacy B5 visit-cap controls (legacy adaptive stop and root cert retained). Exact solved root exit distinct from active allocation. Actual outcomes, costs, root matches, selected backup calibration and transfer in REPORT114.json. Same upper cap is not same realized cost/CPU; zero-call iterations not free CPU. New mode serial only. KG and predictive entropy surrogate assumptions not actual iid MCTS, no claim of optimality. No default promotion. No new N1 training, four prior scratch models exploratory only.
""",
    )
    drift = md(
        "DRIFT114.md",
        """Re-read original Git objects 15f3a198,3bcaa435,7241ad0c and hashes matched. P1 active resident GM-like computation controller reintroduced: choose additional root computation before paying, price by actual paid/attempt receipt, stop when exact winner or finite resource limit. Preserve original lower-tree QUARTZ and root proof family. P2 scoped historical success unchanged, common evaluator and stronger matched solver controls. P3 information and decision value distinct, predictive entropy vs KG tested, no literal IIT Phi or FEP or measured human signature. P4 physical calls bounded and actual CPU measured, not hard CPU cap. Statistical physics Gibbs proposal/entropy and local interaction backend preserved; independent prior and current proposal regimes. No native subagent, serial fallback, GPU/full CI absent. Do not overinterpret exact readout success as independent adaptive scheduling improvement.
""",
    )
    nx = md(
        "NEXT114.md",
        """# Next executable cycle
Use actual N6 receipts, not another blind KG threshold sweep. First separate proven root readout gain from NN-cap allocation: same B5, same final visit rule, exact root readout on/off and fixed/NN cap crossed; compare early exact stop and controller overhead. Use actual realized-cost frontier; if K/H fail Q, retain safe root/resource actions and rework candidate acquisition to include two-step conditional value or root proof-vs-NN alternatives with materialized-state receipts. Need matched causal continuation utility not merely flip prediction; prospective paired interventions on distinct families, common tail, frozen utility and resource-price contract. Preserve positive exact certificates, do not replace with calibrated guesses. N1 stronger evaluator training remains open; new multi-seed adequately trained teacher models and per-model heldout preregistration, no scratch-pilot promotion. Parallel hard cap requires evaluator ticket reservations before calls; no extrapolation of serial theorem. CPU upper cap requires separate measurement/accounting. No automatic next loop.
""",
    )
    commit(
        "C10",
        "Close active NN-budget study, preserve causal next work and limitations",
        [f, D / "REPORT114.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
