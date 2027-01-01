from checkpoint113 import *
import random, gzip, collections as C

sys.path.insert(0, str(ROOT / "scripts/p2"))
import p2bench as b

PY = ROOT.parent / "quartz_p2_env_20261201/bin/python"
EV = P2 / "results_p2/exit/exit1.pt"
OLD = RUN112 / "mcts_demo112"
NEW = RUN / "mcts_demo113"
FLAGS = {"S5": 4119, "B5": 8215, "T5": 16407}


def prepare():
    for m, f in FLAGS.items():
        b.ARM_BASES[m] = {"meta_cert": f}


def plan():
    rng = random.Random(11320261202)
    seen = set()
    sources = {}
    games = 0
    # Exact 4-stone positions in every available historical comparison/training file (include O4 starts).
    for f in sorted((P2 / "results_p2").glob("*/*.jsonl")) + sorted(
        (P2 / "results_p2").glob("*/*.jsonl.txt")
    ):
        n = 0
        for l in f.open():
            if not l.strip():
                continue
            q = json.loads(l)
            oid = q.get("opening_id", "")
            ms = q.get("moves") or []
            if not oid.startswith(("O2_", "O4_")):
                continue
            h = list(map(int, oid.split("_")[1:]))
            if len(h) < 4:
                if len(ms) < 4 - len(h):
                    continue
                h += [x["best"] for x in ms[: 4 - len(h)]]
            if len(h) >= 4 and len(set(h[:4])) == 4 and all(0 <= x < 49 for x in h[:4]):
                seen.add(b.canonical(h[0:4:2], h[1:4:2]))
                n += 1
        if n:
            sources[str(f)] = dict(sha256=sha(f), games=n)
            games += n
    p = read(P2D / "heldout_openings.json")
    for q in p["openings"]:
        h = q["moves"]
        seen.add(b.canonical(h[::2], h[1::2]))
    for v in read(P111 / "PLAN111.json")["panels"].values():
        for q in read(v["path"])["openings"]:
            h = q["moves"]
            seen.add(b.canonical(h[::2], h[1::2]))
    for f in sorted(RUN111.glob("*/*.jsonl")):
        sources[str(f)] = dict(sha256=sha(f), games=sum(1 for _ in f.open()))
    for v in read(P112 / "PLAN112.json")["panels"].values():
        for q in read(v["path"])["openings"]:
            h = q["moves"]
            seen.add(b.canonical(h[::2], h[1::2]))
    for f in sorted(RUN112.glob("*/*.jsonl")):
        sources[str(f)] = dict(sha256=sha(f), games=sum(1 for _ in f.open()))
    initial = len(seen)
    panels = {}
    for split, n in [("dev", 12), ("arena", 20), ("train", 80), ("transfer", 12)]:
        rows = []
        while len(rows) < n:
            z = rng.sample(range(49), 4)
            a, c = b.canonical(z[::2], z[1::2])
            if (a, c) in seen:
                continue
            seen.add((a, c))
            h = [a[0], c[0], a[1], c[1]]
            rows.append(
                dict(
                    opening_id="O4_" + "_".join(f"{i:02}" for i in h),
                    moves=h,
                    split=split,
                    sha=hashlib.sha256(json.dumps((a, c)).encode()).hexdigest()[:16],
                )
            )
        p = D / ("OPEN_" + split.upper() + "113.json")
        write(p, dict(openings=rows, seed=11320261202, scope=split))
        panels[split] = dict(path=str(p), sha256=sha(p), n=n)
    write(
        D / "PLAN113.json",
        dict(
            prior_positions=initial,
            source_games=games,
            sources=sources,
            panels=panels,
            models={
                "X1": {"path": str(EV), "sha256": sha(EV)},
                "101": {"path": b.MODELS["101"][0], "sha256": b.MODELS["101"][1]},
            },
            dev=[["S5", "E5"], ["B5", "E5"], ["T5", "S5"], ["T5", "B5"], ["T5", "M5"]],
            arena=[["T5", "E5"], ["T5", "M5"], ["T5", "F3"]],
            train=[["A1", "A1"], ["C3L", "C3L"]],
            transfer=[["T5", "A1"], ["A1_32", "A1"]],
            budget=64,
            workers=2,
            block=4,
            training=dict(
                seeds=[11331, 11332],
                epochs=4,
                validation_families=16,
                batch=128,
                teacher="X1",
                threads=4,
            ),
            scope="exploratory same-evaluator native pilot, matched teacher training with independent initialization seeds; not P2 NI or evaluator generalization confirmation",
        ),
    )


def smoke(binary):
    import numpy as np, torch

    prepare()
    torch.set_num_threads(1)
    b.RUST_BINARY = str(binary)
    b.MODELS["X1"] = (str(EV), sha(EV))
    op = read(D / "OPEN_DEV113.json")["openings"]
    sides = {s: b.Side(s + "_t1@64", "X1") for s in ("E5", "M5", "F3", *FLAGS)}
    rows = []
    try:
        for q in op[:8]:
            a = np.zeros(49, dtype=np.int8)
            for i, m in enumerate(q["moves"]):
                a[m] = 1 if i % 2 == 0 else -1
            out = {s: v.move(a, 1) for s, v in sides.items()}
            for s in FLAGS:
                z = out[s]
                m = z.get("meta") or {}
                if not m.get("acted"):
                    p = m.get("proof111")
                    assert p is not None and "window_visits" in p, (
                        "missing proof113 receipt"
                    )
                    assert p["window_visits"] > 0
                    assert (
                        p["shared_children"] <= p["states"]
                        and p["shared_parents"] <= p["shared_children"] + 49
                    )
                    if s == "S5":
                        assert p["shared_parents"] == p["shared_children"] == 0
                assert z["ec"] == z["rows"] and a[z["best"]] == 0
                for k in ("best", "it", "ec", "rows", "v", "stop"):
                    assert z[k] == out["E5"][k], (q, s, k, z[k], out["E5"][k])
            rows.append(dict(opening=q, arms=out))
    finally:
        for v in sides.values():
            v.close()
    assert any(
        (x["arms"]["T5"].get("meta", {}).get("proof111") or {}).get(
            "shared_children", 0
        )
        > 0
        for x in rows
    )
    print(json.dumps(rows, sort_keys=True))


def freeze(name, files):
    write(D / name, dict(files={str(p): sha(p) for p in files}))


def check(name):
    for p, h in read(D / name)["files"].items():
        assert sha(p) == h, p


def run(split):
    check("RUNFREEZE113.json")
    p = read(D / "PLAN113.json")
    assert sha(EV) == p["models"]["X1"]["sha256"]
    assert sha(p["models"]["101"]["path"]) == p["models"]["101"]["sha256"]
    panel = Path(p["panels"][split]["path"])
    assert sha(panel) == p["panels"][split]["sha256"]
    env = os.environ.copy()
    env.update(
        P2_RUST_BINARY=str(NEW),
        QUARTZ_NO_COMPILE="1",
        QUARTZ_DISABLE_NN_CACHE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    for x, y in p[split]:
        out = RUN / split / (x + "__" + y + ".jsonl")
        out.parent.mkdir(exist_ok=True)
        assert not out.exists()
        args = [
            str(PY),
            str(ROOT / "scripts/p2/p2bench.py"),
            "--x",
            x + "@64",
            "--y",
            y + "@64",
            "--models",
            "101" if split == "transfer" else "X1=" + str(EV),
            "--openings-file",
            str(panel),
            "--workers",
            str(p["workers"]),
            "--block",
            str(p["block"]),
            "--out",
            str(out),
        ]
        with out.with_suffix(".log").open("w") as f:
            r = subprocess.run(
                args, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT
            )
        assert r.returncode == 0, out.with_suffix(".log").read_text()[-2000:]
        lines = out.read_text().splitlines()
        assert len(lines) == 2 * p["panels"][split]["n"], (out, len(lines))
        print(split, x, y, len(lines), flush=True)


def summarize(split):
    p = read(D / "PLAN113.json")
    rows = {}
    panel = read(Path(p["panels"][split]["path"]))["openings"]
    ids = {x["opening_id"] for x in panel}
    for x, y in p[split]:
        f = RUN / split / (x + "__" + y + ".jsonl")
        q = [json.loads(l) for l in f.open()]
        m = read(f.with_suffix(".manifest.json"))
        assert (
            m["binary_sha256"] == sha(NEW)
            and m["openings_file_sha256"] == p["panels"][split]["sha256"]
        )
        assert {(g["opening_id"], g["x_black"]) for g in q} == {
            (i, c) for i in ids for c in (True, False)
        } and len(q) == 2 * len(ids)
        by = {k: C.Counter() for k in ("X", "Y")}
        restarts = 0
        for g in q:
            h = list(map(int, g["opening_id"].split("_")[1:]))
            board = [0] * 49
            pl = 1
            for mv in h:
                board[mv] = pl
                pl = -pl
            own = {k: C.Counter() for k in ("X", "Y")}
            winner = 0
            for i, z in enumerate(g["moves"]):
                s = "X" if ((pl == 1) == g["x_black"]) else "Y"
                assert s == z["side"]
                mv = z["best"]
                assert 0 <= mv < 49 and not board[mv] and not z.get("illegal")
                board[mv] = pl
                assert z["rows"] == z["ec"] or z.get("server_restart")
                restarts += bool(z.get("server_restart"))
                w = own[s]
                w.update(
                    moves=1,
                    ec=z["ec"],
                    rows=z["rows"],
                    cpu=z["srv_cpu_ms"] + z["py_cpu_ms"],
                    wall=z["wall_ms"],
                )
                u = (z.get("meta") or {}).get("proof111")
                if u:
                    assert (
                        u["profiles"] >= u["states"] - u.get("cache_hits", 0)
                        and u["probes"] <= 49 * u["states"]
                        and u["screened"] <= u["candidates"]
                    )
                    assert u.get("delta_checks", 0) <= u["candidates"] and u.get(
                        "pressure_rejects", 0
                    ) <= u.get("delta_checks", 0)
                    if (g["x"] if s == "X" else g["y"]).startswith("R5"):
                        assert u["cache_hits"] + u["cache_misses"] == u["states"]
                    assert u.get("shared_children", 0) <= u["states"]
                    assert u.get("window_visits", 0) >= 88 * u.get("shared_parents", 0)
                    w.update(u)
                if b.winner_after(board, mv, pl):
                    winner = pl
                    assert i == len(g["moves"]) - 1
                    break
                pl = -pl
            if not winner:
                assert all(board)
            expect = 0.5 if not winner else float((winner == 1) == g["x_black"])
            assert g["x_score"] == expect
            for s in ("X", "Y"):
                assert all(own[s][k] == g["agg"][s][k] for k in ("moves", "ec", "rows"))
                by[s].update(own[s])
        X, Y = by.values()
        score = sum(g["x_score"] for g in q) / len(q)

        def per(z, k):
            return z[k] / z["moves"]

        # paired opening bootstrap, same physical metrics as frozen P2 but exploratory only.
        groups = C.defaultdict(list)
        for g in q:
            groups[g["opening_id"]].append(g)
        vals = list(groups.values())
        rng = random.Random(1139)
        rs = []
        qs = []
        for _ in range(2000):
            samp = [g for _ in vals for g in rng.choice(vals)]
            qs.append(sum(g["x_score"] for g in samp) / len(samp))
            es = {
                s: (
                    sum(g["agg"][s]["ec"] for g in samp),
                    sum(g["agg"][s]["moves"] for g in samp),
                )
                for s in ("X", "Y")
            }
            if es["Y"][0] and es["X"][1] and es["Y"][1]:
                rs.append((es["X"][0] / es["X"][1]) / (es["Y"][0] / es["Y"][1]))

        def ci(v):
            v = sorted(v)
            return (
                [v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))]]
                if v
                else None
            )

        rows[x + "__" + y] = dict(
            x=x,
            y=y,
            games=len(q),
            score=score,
            score_ci=ci(qs),
            ec_ratio=per(X, "ec") / per(Y, "ec"),
            ec_ratio_ci=ci(rs),
            cpu_ratio=per(X, "cpu") / per(Y, "cpu"),
            wall_ratio=per(X, "wall") / per(Y, "wall"),
            counts={s: dict(z) for s, z in by.items()},
            restarts=restarts,
            sha256=sha(f),
            manifest_sha=sha(f.with_suffix(".manifest.json")),
            scope="exploratory, not noninferiority",
        )
    write(D / ("SUMMARY_" + split.upper() + "113.json"), rows)
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "plan":
        plan()
    elif cmd == "smoke":
        smoke(OLD if sys.argv[2] == "old" else NEW)
    elif cmd == "run":
        run(sys.argv[2])
    elif cmd == "summary":
        print(json.dumps(summarize(sys.argv[2]), sort_keys=True))
