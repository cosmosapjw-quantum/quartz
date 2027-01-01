from checkpoint113 import *
import experiment113 as ex
import collections as C, random, statistics as st, math


def c07():
    ex.run("arena")
    rows = ex.summarize("arena")
    v = rows["T5__E5"]
    credit(
        "113:arena:" + sha(D / "SUMMARY_ARENA113.json"),
        {"T5": 0.1 * (1 - v["cpu_ratio"])} if not v["restarts"] else {},
        20,
    )
    f = md(
        "C07.md",
        """Independent EXIT1 120 games on 20 openings: T5/E5 exact kernel comparator, T5/M5 restricted candidate control, T5/F3 shallower control. Actual NN and CPU costs, paired cluster intervals, exact rule replay. No independent NI. Training pilot code frozen now before generation: 160 games per teacher, 64/16 opening-group split, same sample count, 4 epochs, 2 matched independent initialization seeds per teacher, exact D4-overlap removal in validation, 64 win/64 unique-block diagnostic drawn before fitting, no model selection, frozen 12 fresh transfer families.""",
    )
    commit(
        "C07",
        "Execute independent native arena and freeze enlarged evaluator pilot",
        [f, D / "SUMMARY_ARENA113.json", D / "coding_end113.py", D / "train113.py"],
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


def timing():
    import numpy as np, torch

    ex.prepare()
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(ex.NEW)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    arms = ("F3", "M5", "E5", "S5", "B5", "T5")
    sides = {s: ex.b.Side(s + "_t1@64", "X1") for s in arms}
    rows = []
    rng = random.Random(1138)
    try:
        old = read(RUN / "GREEN113.log")
        qs = [x["opening"] for x in old if x["arms"]["E5"]["ec"] > 0][:5]
        for q in qs:
            board = np.zeros(49, dtype=np.int8)
            for i, m in enumerate(q["moves"]):
                board[m] = 1 if i % 2 == 0 else -1
            for side in sides.values():
                side.move(board, 1)
            for rep in range(4):
                names = list(sides)
                rng.shuffle(names)
                obs = {}
                for n in names:
                    z = sides[n].move(board, 1)
                    assert z["rows"] == z["ec"]
                    obs[n] = z
                    rows.append(dict(arm=n, root=q["opening_id"], rep=rep, receipt=z))
                for a in ("S5", "B5", "T5"):
                    for k in ("best", "it", "ec", "rows", "v", "stop"):
                        assert obs[a][k] == obs["E5"][k]
                    u = obs[a]["meta"]["proof111"]
                    v = obs["E5"]["meta"]["proof111"]
                    assert (
                        u["states"],
                        u["positive"],
                        u["negative"],
                        u["delta_checks"],
                    ) == (v["states"], v["positive"], v["negative"], v["delta_checks"])
                    if a in ("S5", "T5"):
                        assert u["triple_checks"] <= v["triple_checks"]
    finally:
        for side in sides.values():
            side.close()
    write(RUN / "TIMING113.json", rows)
    out = {}
    for n in sides:
        zs = [r["receipt"] for r in rows if r["arm"] == n]
        tot = C.Counter()
        for z in zs:
            tot.update(z.get("meta", {}).get("proof111") or {})
        out[n] = dict(
            n=len(zs),
            median_wall_ms=st.median(z["wall_ms"] for z in zs),
            median_cpu_ms=st.median(z["srv_cpu_ms"] + z["py_cpu_ms"] for z in zs),
            calls=sum(z["ec"] for z in zs),
            proof=dict(tot),
        )
    write(D / "TIMING113.json", out)
    print("TIMING", json.dumps(out), flush=True)
    signals = {
        a: 0.1 * (1 - out[a]["median_cpu_ms"] / out["E5"]["median_cpu_ms"])
        for a in ("S5", "B5", "T5")
    }
    credit("113:timing:" + sha(D / "TIMING113.json"), signals, len(qs))


def cognitive():
    from sibling113 import profile, shallow, bits, sparse

    # Candidate outcomes are exact proof success, not causal game outcomes.
    def rows(paths, exclude):
        seen = set()
        out = []
        for path in paths:
            for line in path.open():
                g = json.loads(line)
                board = [0] * 49
                pl = 1
                for m in map(int, g["opening_id"].split("_")[1:]):
                    board[m] = pl
                    pl = -pl
                for z in g["moves"]:
                    A = [i for i, v in enumerate(board) if v == pl]
                    B = [i for i, v in enumerate(board) if v == -pl]
                    key = ex.b.canonical(A, B)
                    if key not in seen and key not in exclude:
                        seen.add(key)
                        a = sum(1 << i for i in A)
                        b = sum(1 << i for i in B)
                        p = profile(a, b, 7, 4)
                        e, w, gg, tr = p
                        if shallow(p) is None and not (
                            w[1] and shallow(profile(b, a | w[1], 7, 4)) == 1
                        ):
                            for m in bits(w[1] or e):
                                r = gg[0].get(m, 0)
                                if r.bit_count() != 1:
                                    continue
                                pot = any(
                                    (v & ~(m | r)).bit_count() >= 2
                                    for x, v in gg[0].items()
                                    if not x & (m | r)
                                ) or any(t & m and not t & r for t in tr)
                                pressure = (gg[1].get(r, 0) & ~m).bit_count() < 2
                                y = int(sparse(p, m, r)[0])
                                assert not y or (pot and pressure)
                                out.append((int(pot), int(pressure), y))
                    board[z["best"]] = pl
                    pl = -pl
        return out, seen

    tr, seen = rows(
        sorted(RUN112.glob("dev/*.jsonl")) + sorted(RUN112.glob("arena/*.jsonl")), set()
    )
    te, _ = rows(sorted((RUN / "arena").glob("*.jsonl")), seen)
    result = {}
    for name, idx in [
        ("global", ()),
        ("potential", (0,)),
        ("pressure", (1,)),
        ("joint", (0, 1)),
    ]:
        counts = C.defaultdict(lambda: [1, 1])
        for r in tr:
            counts[tuple(r[i] for i in idx)][r[2]] += 1
        ps = [
            counts[tuple(r[i] for i in idx)][1] / sum(counts[tuple(r[i] for i in idx)])
            for r in te
        ]
        result[name] = dict(
            brier=sum((p - r[2]) ** 2 for p, r in zip(ps, te)) / len(te)
            if te
            else None,
            logloss=-sum(math.log(p if r[2] else 1 - p) for p, r in zip(ps, te))
            / len(te)
            if te
            else None,
        )
    out = dict(
        train_candidates=len(tr),
        test_candidates=len(te),
        train_positive=sum(r[2] for r in tr),
        test_positive=sum(r[2] for r in te),
        metrics=result,
        scope="canonical root proof candidate prediction, descriptive, no causal or IIT equivalence",
    )
    write(D / "COGNITIVE113.json", out)
    print("COGNITIVE", json.dumps(out), flush=True)


def c08():
    timing()
    cognitive()
    import train113

    train113.run()
    w = read(D / "MATHHARNESS113.json")
    w["seq113_proposal"]["separate_training_pilot"] = read(D / "TRAIN_PILOT113.json")
    write(D / "MATHHARNESS113.json", w)
    f = md(
        "C08.md",
        """Matched serial timing, exact action/visits/value/cost/positive/negative receipt parity, 5 roots x4 reps x6 arms with random arm order, warmup excluded. New native window and triple counters; CPU shared host, process-clock quantization. Joint-channel prediction on D4-distinct historical and fresh root candidates. Four scratch evaluators from matched teacher sample budgets, two independent seeds, four epochs, diagnostic tactical bank, new opening transfer. Separate regime, no NI or generality claim. Actual models, teacher data and transfer raw evidence backed up.""",
    )
    commit(
        "C08",
        "Verify same-root cost, joint information and multi-seed evaluator pilot",
        [
            f,
            D / "TIMING113.json",
            D / "COGNITIVE113.json",
            D / "TRAINLOCK113.json",
            D / "TACTICAL_BANK113.json",
            D / "TRAIN_PILOT113.json",
        ],
    )


def c09():
    for split in ("dev", "arena"):
        f = D / ("SUMMARY_" + split.upper() + "113.json")
        h = sha(f)
        ex.summarize(split)
        assert sha(f) == h
    ex.check("RUNFREEZE113.json")
    env = os.environ.copy()
    env.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin113_target_20261202"),
        CARGO_PROFILE_RELEASE_LTO="thin",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_BUILD_JOBS="4",
    )
    for name, test in (
        ("PROOFREG113", "mcts::proof111::tests"),
        ("METAREG113", "mcts::meta::tests"),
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
                    "--nocapture",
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
    with (RUN / "THEORY_RECHECK113.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "sibling113.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK113.json") == read(D / "THEORY_CHECK113.json")
    for p, h in read(D / "SOURCE113.json")["inputs"].items():
        assert sha(p) == h, p
    for p, h in read(D / "HISTORICAL113.json")["sources"].items():
        assert sha(p) == h
    for v in read(D / "TRAINLOCK113.json")["models"].values():
        assert sha(v["path"]) == v["sha256"]
    for v in read(D / "TRAINLOCK113.json")["sources"].values():
        assert sha(v["path"]) == v["sha256"]
    assert git("rev-parse", "research/quartz-origin112-incremental-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE113.json")["p2"]
    )
    ct = C.Counter()
    for split in ("dev", "arena"):
        for v in read(D / ("SUMMARY_" + split.upper() + "113.json")).values():
            ct.update(
                games=v["games"],
                moves=sum(z["moves"] for z in v["counts"].values()),
                rows=sum(z["rows"] for z in v["counts"].values()),
                restarts=v["restarts"],
                proof_states=sum(z.get("states", 0) for z in v["counts"].values()),
                shared_children=sum(
                    z.get("shared_children", 0) for z in v["counts"].values()
                ),
            )
    pilot = C.Counter()
    for f in [
        *sorted((RUN / "train").glob("*_teacher.jsonl")),
        *sorted((RUN / "transfer").glob("*.jsonl")),
    ]:
        for l in f.open():
            g = json.loads(l)
            board = [0] * 49
            pl = 1
            win = 0
            for m in map(int, g["opening_id"].split("_")[1:]):
                board[m] = pl
                pl = -pl
            for i, z in enumerate(g["moves"]):
                m = z["best"]
                assert 0 <= m < 49 and not board[m] and z["rows"] == z["ec"]
                board[m] = pl
                if ex.b.winner_after(board, m, pl):
                    win = pl
                    assert i == len(g["moves"]) - 1
                    break
                pl = -pl
            if not win:
                assert all(board)
            assert g["x_score"] == (
                0.5 if not win else float((win == 1) == g["x_black"])
            )
            pilot.update(
                games=1, moves=len(g["moves"]), rows=sum(z["rows"] for z in g["moves"])
            )
    assert pilot["games"] == 512
    write(
        D / "AUDIT113.json",
        dict(
            core=dict(ct),
            pilot=dict(pilot),
            theory_rechecked=True,
            python_compile=True,
            rust_proof=(RUN / "PROOFREG113.log").read_text().splitlines()[-2:],
            rust_meta=(RUN / "METAREG113.log").read_text().splitlines()[-2:],
            source_unchanged=True,
            scope="orthogonal replay and focused regression, no fresh native subagent/full CI",
        ),
    )
    f = md(
        "C09.md",
        """Exact summary replays, prior source/model hashes, full raw teacher/transfer replay, focused proof/meta tests and theory enumeration. Shared parent context local immutable; terminal child bypass and unsupported rule fallback; work counters compare different unit costs, not CPU cycles. Same serial policy, parallel schedule changes not game-strength effect. Training models share teacher but independent initialization; diagnostic only. No default changed.""",
    )
    commit(
        "C09",
        "Recheck all actual games and native proof/meta regressions",
        [f, D / "AUDIT113.json"],
    )
    print("AUDIT", json.dumps(read(D / "AUDIT113.json")), flush=True)


def c10():
    rows = {
        s: read(D / ("SUMMARY_" + s.upper() + "113.json")) for s in ("dev", "arena")
    }
    write(
        D / "REPORT113.json",
        dict(
            comparisons=rows,
            theory=read(D / "THEORY_CHECK113.json"),
            historical=read(D / "HISTORICAL113.json")["counts"],
            timing=read(D / "TIMING113.json"),
            cognition=read(D / "COGNITIVE113.json"),
            pilot=read(D / "TRAIN_PILOT113.json"),
            audit=read(D / "AUDIT113.json"),
            scope="exact sibling sharing and sparse proof, native CPU exploratory multi-seed pilot; no P2 extension",
        ),
    )
    f = md(
        "REPORT113.md",
        """# Origin113
Parent """
        + BASE
        + """. Exact sibling shared window classification, sparse continuation and combined S5/B5/T5. Same E5 certificate family and serial semantic parity; separate work proxy and CPU result, parallel arena not deterministic parity. Four actual new scratch models on two matched teacher regimes and two seeds, small diagnostic only. Numerical SSOT REPORT113.json. Prior P2 frozen and scoped; no automatic promotion.
""",
    )
    drift = md(
        "DRIFT113.md",
        """Original 15f3a198,3bcaa435,7241ad0c historical objects re-read and hashes matched. P1 exact computation action choice between direct and shared calculation, preserves MCTS and evaluator; eliminate duplicate information, not generic threshold. P2 native historic scope unchanged, same stronger E5 control. P3 joint computational information and shared sufficient representation inspired by FEP/IIT, not human signatures or literal biology. P4 actual physical NN and CPU timing. Domain guard unrestricted k4/7x7, not generic game proof. Origin110 stochastic metareasoning remains distinct future work. No new global bank mass from repeated historical data. Native subagents unavailable, serial fallback; GPU/full CI not tested.
""",
    )
    nx = md(
        "NEXT113.md",
        """# Next executable cycle
N1: inspect actual tactical diagnostics and budget discrimination of four scratch models; grow teacher data and training only if meaningful competence missing, retain independent seeds and grouped/deduplicated validation. For stronger teacher experiment use same-data-matched A1 and C3L trajectories, record generating compute, freeze model hashes and independent openings before per-model NI. Do not infer evaluator population from pilot.
N2: prioritize strongest exact kernel with same-root matched timing; retain S5/B5/T5 components separately. If window work drops without CPU gain, profile native kernel at nanosecond scale and reduce graph materialization or parent class overhead; do not add speculative cache. Next distinct research N6: fixed realized NN/CPU frontier and reinvestment, actual action quality; introduce proof-vs-NN control on real materialized states only with matched solver backend and cost labels. P1/P3 human metacognitive signatures remain open; use actual information acquisition/stop outcomes, no proxy-only promotion. No automatic next loop.
""",
    )
    commit(
        "C10",
        "Close exact sibling research and multi-seed pilot, preserve next cycle",
        [f, D / "REPORT113.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
