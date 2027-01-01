from checkpoint112 import *
import experiment112 as ex
import collections as C, random, gzip, time, statistics as st, math


def credit_panel(split, rows):
    p = read(D / "PLAN112.json")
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
        "112:" + split + ":" + sha(D / ("SUMMARY_" + split.upper() + "112.json")),
        signals,
        p["panels"][split]["n"],
    )


def c07():
    ex.run("arena")
    rows = ex.summarize("arena")
    credit_panel("arena", rows)
    # Freeze pilot code and teacher inputs before creating any training games.
    f = md(
        "C07_ARENA.md",
        """Fixed 20-opening independent EXIT1 panel, 120 complete scheduled games. R5/E5 isolates reuse, R5/M5 same proof horizon family, R5/F3 stronger shallow control. Full receipt/rule replay and paired opening exploratory intervals. Scope no NI. Pre-pilot contract: A1 and C3L each 48 EXIT1-teacher games on same 24 training openings; group split 18/6, equal subsampled train/val sizes, same scratch seed, architecture and two epochs. Two separate new model hashes before fresh 8-opening transfer, R5/A1 and A1@32/A1@64. No claim of competence or independent evaluator population.""",
    )
    commit(
        "C07",
        "Complete independent native arena and freeze bounded evaluator pilot",
        [f, D / "SUMMARY_ARENA112.json", D / "coding_end112.py", D / "train112.py"],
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
    rows = []
    arms = ("F3", "F5", "M5", "D5", "E5", "R5")
    sides = {s: ex.b.Side(s + "_t1@64", "X1") for s in arms}
    rng = random.Random(1128)
    try:
        old = read(RUN / "GREEN112.log")
        qs = [x["opening"] for x in old if x["arms"]["F5"]["ec"] > 0][:5]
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
                for a, b in (("D5", "F5"), ("R5", "E5")):
                    for k in ("best", "it", "ec", "rows", "v", "stop"):
                        assert obs[a][k] == obs[b][k]
    finally:
        for side in sides.values():
            side.close()
    write(RUN / "TIMING112.json", rows)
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
    write(D / "TIMING112.json", out)
    print("TIMING", json.dumps(out), flush=True)


def cognitive():
    from delta112 import profile, shallow, bits, delta

    # Actual previous and new root trajectories, canonical D4 dedup within and between sets.
    def rows(paths, exclude):
        seen = set()
        r = []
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
                        p = profile(a, b)
                        e, w, gg, tr = p
                        if shallow(p) is None and not (
                            w[1] and shallow(profile(b, a | w[1])) == 1
                        ):
                            for m in bits(w[1] or e):
                                q = gg[0].get(m, 0)
                                if q.bit_count() != 1:
                                    continue
                                s = any(
                                    (v & ~(m | q)).bit_count() >= 2
                                    for x, v in gg[0].items()
                                    if not x & (m | q)
                                ) or any(t & m and not t & q for t in tr)
                                t = (gg[1].get(q, 0) & ~m).bit_count() < 2
                                y = int(delta(p, m, q)[0])
                                assert not y or (s and t)
                                r.append((int(s), int(t), y))
                    board[z["best"]] = pl
                    pl = -pl
        return r, seen

    train, seen = rows(sorted(RUN111.glob("*/*.jsonl")), set())
    test, _ = rows(sorted((RUN / "arena").glob("*.jsonl")), seen)
    result = {}
    for name, idx in [
        ("global", ()),
        ("potential", (0,)),
        ("pressure", (1,)),
        ("joint", (0, 1)),
    ]:
        counts = C.defaultdict(lambda: [1, 1])
        for r in train:
            counts[tuple(r[i] for i in idx)][r[2]] += 1
        probs = [
            counts[tuple(r[i] for i in idx)][1] / sum(counts[tuple(r[i] for i in idx)])
            for r in test
        ]
        result[name] = dict(
            brier=sum((p - r[2]) ** 2 for p, r in zip(probs, test)) / len(test)
            if test
            else None,
            logloss=-sum(math.log(p if r[2] else 1 - p) for p, r in zip(probs, test))
            / len(test)
            if test
            else None,
        )
    q = dict(
        train_candidates=len(train),
        test_candidates=len(test),
        train_positive=sum(r[2] for r in train),
        test_positive=sum(r[2] for r in test),
        pressure_extra_reject=sum(r[0] and not r[1] for r in test),
        metrics=result,
        scope="D4 exact root-board dedup and history exclusion, descriptive candidate prediction, not causal game value",
    )
    write(D / "COGNITIVE112.json", q)
    print("COGNITIVE", json.dumps(q), flush=True)


def c08():
    timing()
    cognitive()
    import train112

    train112.run()
    w = read(D / "MATHHARNESS112.json")
    w["seq112_proposal"]["separate_training_pilot"] = read(D / "TRAIN_PILOT112.json")
    write(D / "MATHHARNESS112.json", w)
    f = md(
        "C08_COST.md",
        """Actual paired serial timings (up to five roots x4 reps x6 arms, warmup excluded), D5/F5 and R5/E5 exact semantic equality at every repeated root; CPU shared host and psutil quantization. Joint-channel prediction trained on Origin111 roots and evaluated on new canonical distinct root boards, no D4 overlap. Independent small scratch model pilot trained with A1 versus C3L teacher distributions; matched training sample and validation family separation; both models evaluated on frozen 8-opening transfer, no NI generality. Model files and all teacher/game records backed up. Training regime evidence retained separately, not added to EXIT1 proposal credit.""",
    )
    commit(
        "C08",
        "Measure exact paired costs and execute new evaluator training/transfer pilot",
        [
            f,
            D / "TIMING112.json",
            D / "COGNITIVE112.json",
            D / "TRAINLOCK112.json",
            D / "TRAIN_PILOT112.json",
        ],
    )


def c09():
    for split in ("dev", "arena"):
        f = D / ("SUMMARY_" + split.upper() + "112.json")
        h = sha(f)
        ex.summarize(split)
        assert sha(f) == h
    ex.check("RUNFREEZE112.json")
    env = os.environ.copy()
    env.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin112_target_20261202"),
        CARGO_PROFILE_RELEASE_LTO="thin",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_BUILD_JOBS="4",
    )
    for name, test in (
        ("PROOFREG112", "mcts::proof111::tests"),
        ("METAREG112", "mcts::meta::tests"),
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
    with (RUN / "THEORY_RECHECK112.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "delta112.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK112.json") == read(D / "THEORY_CHECK112.json")
    for p, h in read(D / "SOURCE112.json")["inputs"].items():
        assert sha(p) == h, p
    for p, h in read(D / "HISTORICAL112.json")["sources"].items():
        assert sha(p) == h
    for v in read(D / "TRAINLOCK112.json")["models"].values():
        assert sha(v["path"]) == v["sha256"]
    assert git("rev-parse", "research/quartz-origin111-proof-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE112.json")["p2"]
    )
    count = C.Counter()
    for split in ("dev", "arena"):
        for v in read(D / ("SUMMARY_" + split.upper() + "112.json")).values():
            count.update(
                games=v["games"],
                moves=sum(z["moves"] for z in v["counts"].values()),
                rows=sum(z["rows"] for z in v["counts"].values()),
                restarts=v["restarts"],
                proof_states=sum(z.get("states", 0) for z in v["counts"].values()),
                cache_hits=sum(z.get("cache_hits", 0) for z in v["counts"].values()),
            )
    # Pilot raw audit: each file was fully replayed in bench(); recheck actual receipt cost and terminal outcomes independently.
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
    write(
        D / "AUDIT112.json",
        dict(
            core=dict(count),
            pilot=dict(pilot),
            theory_rechecked=True,
            python_compile=True,
            rust_proof=(RUN / "PROOFREG112.log").read_text().splitlines()[-2:],
            rust_meta=(RUN / "METAREG112.log").read_text().splitlines()[-2:],
            source_unchanged=True,
            scope="same-context orthogonal replay, not fresh native subagent/full CI",
        ),
    )
    f = md(
        "C09_REVIEW.md",
        """Recompute exact summary bytes from raw games, verify source hashes, independent rule replay of all teacher/transfer games, focused Rust regression and theory enumeration. Cache direct full masks, immutable per-search proof mode, bounded locks, unknown deterministic; collisions recompute and tested concurrent. CPU and cache overhead assessed empirically; no lock-free/zero-allocation requirement claimed. Training only two scratch networks same init seed, small teacher/validation data; no N1 generality conclusion. No default changed.""",
    )
    commit(
        "C09",
        "Recheck actual games, native regressions and frozen identities",
        [f, D / "AUDIT112.json"],
    )
    print("AUDIT", json.dumps(read(D / "AUDIT112.json")), flush=True)


def c10():
    rows = {
        s: read(D / ("SUMMARY_" + s.upper() + "112.json")) for s in ("dev", "arena")
    }
    write(
        D / "REPORT112.json",
        dict(
            comparisons=rows,
            theory=read(D / "THEORY_CHECK112.json"),
            historical=read(D / "HISTORICAL112.json")["counts"],
            timing=read(D / "TIMING112.json"),
            cognition=read(D / "COGNITIVE112.json"),
            pilot=read(D / "TRAIN_PILOT112.json"),
            audit=read(D / "AUDIT112.json"),
            scope="exploratory CPU incremental proof and two-model training pilot, no P2 extension/NI",
        ),
    )
    f = md(
        "REPORT112.md",
        """# Origin112
Parent """
        + BASE
        + """. Native exact incremental forcing proof D5/E5 and full-key bounded reuse R5; matched F5/M5/F3, actual receipts. Theory exact delta and caching identity. All stages preserve baseline. REPORT112.json is numerical SSOT for this cycle. New scratch A1/C3L-target pilot is actually executed but too small and single init seed for generality. Distinguish deterministic exactness, CPU economics, performance and evaluator competence. No production promotion. P2 EXIT1 prior remains scoped.
""",
    )
    drift = md(
        "DRIFT112.md",
        """Original Git objects 15f3a198,3bcaa435,7241ad0c read and matched hashes. P1 separate metacognitive computation action DELTA/REUSE/NN: eliminate zero conditional information work; no new paid-tail threshold. P2 heldout frozen, same strong baseline. P3 FEP/IIT-inspired conditional information and memory only, no human signatures or biological claim. P4 measured actual CPU/NN. Game-specific exact backend guarded k4/7x7; selection principle broader but not empirically generalized. Both earlier lineages retained. Prior MathHarness masses updated from actual new paired outcomes, not repeated historical scans. Native agents unavailable, serial fallback; no full CI or GPU.
""",
    )
    nx = md(
        "NEXT112.md",
        """# Next executable cycle
N1: use the actual A1/C3L scratch pilot as environment and data-path evidence, not competence. Grow matched teacher trajectories and independent seeds; use exact grouped holdout before augmentation and compare A1 budget discrimination per evaluator. Freeze distinct heldout families, model hashes and NI margin prior to actual confirmatory games; EXIT1/P2 historical evidence untouched. Select no evaluator based on test outcomes.
N2: retain D5 exact cap parity, E5 full coverage, R5 measured cache hit/cost; if cache net overhead or tiny coverage, prioritize cheaper kernel and proof policy with actual state-level cost. Measure sibling-batch incremental profile reuse (shared parent windows, local changes), not redundant new gates. Investigate conditional proof/NN choice only with actual materialized-state labels and equal proof backend, cache/cost control. N6 reinvest saved evaluations under fixed realized NN or matched CPU, distinguish visits and rows. Preserve failed kernels as components, separate exact proof evidence vs policy effect. No automatic next loop.
""",
    )
    commit(
        "C10",
        "Close incremental proof and actual evaluator pilot, preserve next executable tasks",
        [f, D / "REPORT112.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
