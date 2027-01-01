from checkpoint111 import *
import experiment111 as ex
import collections as C, random, gzip, time, statistics as st, math
from proof_math111 import profile, shallow, bits, solve


def credit_panel(split, rows):
    p = read(D / "PLAN111.json")
    signals = {}
    for v in rows.values():
        if v["restarts"]:
            continue
        z = (
            (v["score"] - 0.5)
            + 0.05 * (1 - v["ec_ratio"])
            + 0.05 * (1 - v["cpu_ratio"])
        )
        signals[v["x"]] = min(signals.get(v["x"], z), z)
    credit(
        "111:" + split + ":" + sha(D / ("SUMMARY_" + split.upper() + "111.json")),
        signals,
        p["panels"][split]["n"],
    )


def c07():
    ex.run("arena")
    rows = ex.summarize("arena")
    credit_panel("arena", rows)
    f = md(
        "C07_ARENA.md",
        """Fixed independent 16-opening, both-role EXIT1 panel. Direct M5-F5 (same proof backend and cap), M5-C3LI and F3-C3LI comparisons. Complete actual games, compare cost/score/CPU and raw computation receipts; no selection from these outcomes, no claim of statistical noninferiority. Separate scheduler benefit from proof-depth benefit. New evidence credit from these runs only.""",
    )
    commit(
        "C07",
        "Complete independent solver-matched EXIT1 arena and credit actual effects",
        [f, D / "SUMMARY_ARENA111.json", D / "coding_end111.py"],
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


def root_states(games):
    for g in games:
        h = list(map(int, g["opening_id"].split("_")[1:]))
        a = b = 0
        for i, m in enumerate(h):
            if i % 2 == 0:
                a |= 1 << m
            else:
                b |= 1 << m
        for z in g["moves"]:
            yield a, b
            a, b = b, a | 1 << z["best"]


def feature_rows(games):
    seen = set()
    rows = []
    for a, b in root_states(games):
        if (a, b) in seen:
            continue
        seen.add((a, b))
        p = profile(a, b)
        e, w, g, tr = p
        if shallow(p) is not None:
            continue
        # Eligible continuation queries only; same decision problem as M5.
        if w[1] and shallow(profile(b, a | w[1])) == 1:
            continue
        for m in bits(w[1] or e):
            r = g[0].get(m, 0)
            if r.bit_count() != 1:
                continue
            old = sum(
                (v & ~(m | r)).bit_count() >= 2
                for x, v in g[0].items()
                if not x & (m | r)
            )
            new = sum(bool(t & m) and not t & r for t in tr)
            pressure = (g[1].get(r, 0) & ~m).bit_count()
            y = int(shallow(profile(a | m, b | r)) == 1)
            x = int(old + 2 * new > 0)
            z = int(pressure <= 1)
            assert not y or (x and z)
            rows.append((a, b, m, x, z, y, old, new, pressure))
    return rows


def cognition():
    hist = P2D / "evidence/heldout/C3LI_64__vs__A1_64.jsonl.gz"
    train = feature_rows(json.loads(l) for l in gzip.open(hist, "rt"))
    # Test on the new arena's direct backend-matched games; remove byte-identical
    # board states appearing in training to avoid exact-position leakage.
    test = feature_rows(json.loads(l) for l in (RUN / "arena/M5__F5.jsonl").open())
    trainboards = {(r[0], r[1]) for r in train}
    test = [r for r in test if (r[0], r[1]) not in trainboards]
    assert train

    def estimate(rows, inds):
        counts = C.defaultdict(lambda: [1, 1])
        for r in rows:
            counts[tuple(r[i] for i in inds)][r[5]] += 1
        return counts

    metrics = {}
    for name, inds in [
        ("global", ()),
        ("potential", (3,)),
        ("pressure", (4,)),
        ("joint", (3, 4)),
    ]:
        counts = estimate(train, inds)
        preds = [
            counts[tuple(r[i] for i in inds)][1]
            / sum(counts[tuple(r[i] for i in inds)])
            for r in test
        ]
        metrics[name] = dict(
            brier=(
                sum((p - r[5]) ** 2 for r, p in zip(test, preds)) / len(test)
                if test
                else None
            ),
            logloss=(
                -sum(math.log(p if r[5] else 1 - p) for r, p in zip(test, preds))
                / len(test)
                if test
                else None
            ),
        )
    # exact new necessary condition; not used to alter frozen arena policy.
    out = dict(
        training_candidates=len(train),
        test_candidates=len(test),
        train_positive=sum(r[5] for r in train),
        test_positive=sum(r[5] for r in test),
        metrics=metrics,
        pressure_screen_additional=sum(r[3] and not r[4] for r in test),
        structural_screen=sum(not r[3] for r in test),
        scope="root trajectories only, candidate labels from exact shallow checks; no game-utility or internal-state generalization claim; exact board overlap removed, D4 orbit not excluded; within-board dependence retained, descriptive",
    )
    write(D / "COGNITIVE111.json", out)
    print("COGNITIVE", json.dumps(out), flush=True)


def timing():
    import numpy as np, torch

    ex.prepare()
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(ex.NEW)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    rows = []
    sides = {s: ex.b.Side(s + "_t1@64", "X1") for s in ("C3LI", *ex.FLAGS)}
    rng = random.Random(1118)
    try:
        # Use the four roots from actual GREEN with positive calls (at most 3).
        old = read(RUN / "GREEN111.log")
        qs = [x["opening"] for x in old if x["arms"]["C3LI"]["ec"] > 0][:3]
        for q in qs:
            board = np.zeros(49, dtype=np.int8)
            for i, m in enumerate(q["moves"]):
                board[m] = 1 if i % 2 == 0 else -1
            for side in sides.values():
                side.move(board, 1)
            for rep in range(3):
                names = list(sides)
                rng.shuffle(names)
                for n in names:
                    z = sides[n].move(board, 1)
                    assert z["rows"] == z["ec"]
                    rows.append(dict(arm=n, root=q["opening_id"], rep=rep, receipt=z))
    finally:
        for side in sides.values():
            side.close()
    write(RUN / "TIMING111.json", rows)
    out = {}
    for n in sides:
        zs = [r["receipt"] for r in rows if r["arm"] == n]
        out[n] = dict(
            n=len(zs),
            median_wall_ms=st.median(z["wall_ms"] for z in zs),
            median_cpu_ms=st.median(z["srv_cpu_ms"] + z["py_cpu_ms"] for z in zs),
            calls=sum(z["ec"] for z in zs),
            profiles=sum(
                (z.get("meta", {}).get("proof111") or {}).get("profiles", 0) for z in zs
            ),
        )
    write(D / "TIMING111.json", out)
    print("TIMING", json.dumps(out), flush=True)


def c08():
    ex.run("transfer")
    rows = ex.summarize("transfer")
    # Fixed historical 101 is a distinct regime; don't pool into X1 operator credit.
    w = read(D / "MATHHARNESS111.json")
    w["seq111_proposal"].setdefault("separate_regimes", {})["historical101"] = rows
    write(D / "MATHHARNESS111.json", w)
    timing()
    cognition()
    f = md(
        "C08_COST.md",
        """12 actual games using historical checkpoint101, not independently trained EXIT evaluator, reported as diagnostic stratum only. Same-binary serial timing on same three roots, randomized arm order, warmup excluded, 45 requests if three roots present; CPU clock quantization and shared host limit precision. Predictive information diagnostic: fit candidate witness probability on historical roots and test new arena root candidates, remove byte-identical training boards; compare potential-only, reply pressure-only and joint Brier/log loss. New exact reply-pressure necessary condition is recorded but not activated in frozen policy. No direct causal or neural/IIT equivalence.""",
    )
    commit(
        "C08",
        "Measure transfer diagnostic, actual CPU timing and joint-information prediction",
        [
            f,
            D / "SUMMARY_TRANSFER111.json",
            D / "TIMING111.json",
            D / "COGNITIVE111.json",
        ],
    )
    print("TRANSFER_RESULTS", json.dumps(rows), flush=True)


def c09():
    # Recompute from raw files and compare exact summary bytes, not just counters.
    for split in ("dev", "arena", "transfer"):
        f = D / ("SUMMARY_" + split.upper() + "111.json")
        h = sha(f)
        ex.summarize(split)
        assert sha(f) == h
    env = os.environ.copy()
    env.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin111_target_20261202"),
        CARGO_PROFILE_RELEASE_LTO="thin",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_BUILD_JOBS="4",
    )
    with (RUN / "RUSTREG111.log").open("w") as o:
        r = subprocess.run(
            [
                "cargo",
                "test",
                "--release",
                "--bin",
                "mcts_demo",
                "mcts::meta::tests",
                "--",
                "--test-threads=2",
            ],
            cwd=ROOT,
            env=env,
            stdout=o,
            stderr=subprocess.STDOUT,
        )
    assert r.returncode == 0, (RUN / "RUSTREG111.log").read_text()[-3000:]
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
    with (RUN / "THEORY_RECHECK111.json").open("w") as o:
        subprocess.run(
            [sys.executable, str(D / "proof_math111.py")], check=True, stdout=o
        )
    assert read(RUN / "THEORY_RECHECK111.json") == read(D / "THEORY_CHECK111.json")
    ex.check("RUNFREEZE111.json")
    # Verify historical P2 input bytes still match and original branch refs unchanged.
    for p, h in read(D / "SOURCE111.json")["inputs"].items():
        assert sha(p) == h, p
    assert git("rev-parse", "research/quartz-p2-native-20261201") == BASE
    assert (
        git("rev-parse", "research/quartz-origin110-sequential-20261201")
        == read(D / "SOURCE111.json")["origin110"]
    )
    count = C.Counter()
    for split in ("dev", "arena", "transfer"):
        for v in read(D / ("SUMMARY_" + split.upper() + "111.json")).values():
            count.update(
                games=v["games"],
                moves=sum(z["moves"] for z in v["counts"].values()),
                rows=sum(z["rows"] for z in v["counts"].values()),
                restarts=v["restarts"],
                proof_states=sum(z.get("states", 0) for z in v["counts"].values()),
            )
    write(
        D / "AUDIT111.json",
        dict(
            counts=dict(count),
            theory_rechecked=True,
            python_compile=True,
            rust_meta_regression=(RUN / "RUSTREG111.log").read_text().splitlines()[-2:],
            source_unchanged=True,
            scope="same-context orthogonal rule replay and reference algorithms; no fresh native subagent or full CI; exact fast2 identity in serial not parallel game equality",
        ),
    )
    f = md(
        "C09_REVIEW.md",
        """Actual rule and cost replay on all dev/arena/transfer games; exact summaries regenerated and identical. Existing meta regression tests, new proof unit test, independent Python exhaustive minimax rerun, source freeze and historical input hashes checked. Audit risks: eager proof queries may repeat before TT lookup, receipt counts attempts not unique solved nodes; 4-thread nondeterminism, small exploratory panels, no full CI. Solver-matched F5/M5 is not an implementation of published MCTS-Solver (only exact leaf substitution); the distinction is preserved.""",
    )
    commit(
        "C09",
        "Replay all actual games, original meta regression and source immutability",
        [f, D / "AUDIT111.json"],
    )
    print("AUDIT", json.dumps(read(D / "AUDIT111.json")), flush=True)


def c10():
    rows = {
        s: read(D / ("SUMMARY_" + s.upper() + "111.json"))
        for s in ("dev", "arena", "transfer")
    }
    report = {
        "comparisons": rows,
        "theory": read(D / "THEORY_CHECK111.json"),
        "historical": read(D / "HISTORICAL111.json")["counts"],
        "timing": read(D / "TIMING111.json"),
        "cognition": read(D / "COGNITIVE111.json"),
        "audit": read(D / "AUDIT111.json"),
        "scope": "exploratory CPU pilot after scoped P2 success, not generalization or release; no N1 training",
    }
    write(D / "REPORT111.json", report)
    f = md(
        "REPORT111.md",
        """# Origin111
P2 native frozen parent: """
        + BASE
        + """. Actual native 7x7 k4 exact leaf backend. F2 matches old semantics, F3 direct forks, F5 and M5 bounded forcing continuation. F5/M5 share cap and proof checks; M5 prunes zero potential and ranks positive potential. R01-R10 and C01-C10 scoped to these results. See REPORT111.json for actual direct game outcomes, counts, cost intervals, timing, cognitive ablation and audit. P2 remains achieved only for frozen EXIT1 test; new results exploratory. New controller must not be silently promoted. N1 not executed; historical 101 is not new independent training. No literal FEP/IIT. No external solver superiority established.
""",
    )
    drift = md(
        "DRIFT111.md",
        """Original objects 15f3a198, 3bcaa435, 7241ad0c re-read and hashed in SOURCE111. P1 computation action now before NN acquisition, exact proof gate, not generic black-box tuning. P2 native prior confirms scoped cost/quality; new experiments compare strong C3LI and same-backend F5. P3 only noncircular computational information diagnostics, not measured human signatures. P4 actual CPU/physical evaluation receipts. Game-specific monotone placement backend explicitly guarded; control logic transferable only conditionally. Origin110 and P2 diverged at 53991141; reuse component evidence not unverified merge. Historical state and full P2 data preserved. Stage count not scientific strength. Native subagent unavailable; CPU only; no new model trained, no release.
""",
    )
    nextf = md(
        "NEXT111.md",
        """# Next executable study
N1/N3 is now the primary generality target: independently train A1-target evaluator and independent C3L seed under matched architecture, data budgets and encoding. Use per-evaluator held-out preregistered tests; no reuse of this panel for confirmation. Preserve EXIT1 SHA.
N2: implement tighter proof controller using exact post-reply opponent-threat count (>=2 precludes win3 absent own immediate) and incremental graph update; compare cap4 same backend and full oracle on actual materialized states, not merely root proxies. If deeper proof itself supplies most gain, keep the strongest simple solver policy as mandatory comparator; separate acquisition scheduling effect from new proof horizon. Explore proof-aware TT cache to avoid repeated eager probes; verify identity and concurrency. N6 fixed realized NN/cost comparison and reinvestment after these.
Retain Origin110 optional Bellman and joint predictive machinery for selecting proof vs NN, not extra mandatory purchase. Use calibrated transition/cost model with evidence and independent prospective contrasts. No automatic next cycle.
""",
    )
    commit(
        "C10",
        "Close scoped native proof research, preserve negative results and executable next study",
        [f, D / "REPORT111.json", drift, nextf],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
