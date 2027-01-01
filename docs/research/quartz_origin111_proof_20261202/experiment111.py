from checkpoint111 import *
import random, gzip, collections as C

sys.path.insert(0, str(ROOT / "scripts/p2"))
import p2bench as b

PY = ROOT.parent / "quartz_p2_env_20261201/bin/python"
EV = P2 / "results_p2/exit/exit1.pt"
OLD = P2 / "target_m1/release/mcts_demo"
NEW = RUN / "mcts_demo111"
FLAGS = {"F2": 55, "F3": 87, "F5": 151, "M5": 279}


def prepare():
    for m, f in FLAGS.items():
        b.ARM_BASES[m] = {"meta_cert": f}


def plan():
    rng = random.Random(11120261202)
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
    initial = len(seen)
    panels = {}
    for split, n in [("dev", 12), ("arena", 16), ("transfer", 6)]:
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
        p = D / ("OPEN_" + split.upper() + "111.json")
        write(p, dict(openings=rows, seed=11120261202, scope=split))
        panels[split] = dict(path=str(p), sha256=sha(p), n=n)
    write(
        D / "PLAN111.json",
        dict(
            prior_positions=initial,
            source_games=games,
            sources=sources,
            panels=panels,
            models={
                "X1": {"path": str(EV), "sha256": sha(EV)},
                "101": {"path": b.MODELS["101"][0], "sha256": b.MODELS["101"][1]},
            },
            dev=[
                ["F2", "C3LI"],
                ["F3", "F2"],
                ["F5", "F3"],
                ["M5", "F5"],
                ["M5", "C3LI"],
            ],
            arena=[["M5", "F5"], ["M5", "C3LI"], ["F3", "C3LI"]],
            transfer=[["M5", "C3LI"]],
            budget=64,
            workers=2,
            block=4,
            scope="exploratory solver-matched pilot; fresh D4 openings disjoint from available P2 historical 4-stone states; no NI certification or independent training",
        ),
    )


def smoke(binary):
    import numpy as np, torch

    prepare()
    torch.set_num_threads(1)
    b.RUST_BINARY = str(binary)
    b.MODELS["X1"] = (str(EV), sha(EV))
    op = read(D / "OPEN_DEV111.json")["openings"]
    sides = {s: b.Side(s + "_t1@64", "X1") for s in ("C3LI", *FLAGS)}
    rows = []
    try:
        for q in op[:5]:
            a = np.zeros(49, dtype=np.int8)
            for i, m in enumerate(q["moves"]):
                a[m] = 1 if i % 2 == 0 else -1
            out = {s: v.move(a, 1) for s, v in sides.items()}
            # Same budget and exact F2 leaf semantics, deterministic serial.
            for k in ("best", "it", "ec", "rows", "v", "stop"):
                assert out["F2"][k] == out["C3LI"][k], (
                    q,
                    k,
                    out["F2"][k],
                    out["C3LI"][k],
                )
            for s in FLAGS:
                z = out[s]
                if not z.get("meta", {}).get("acted"):
                    p = z.get("meta", {}).get("proof111")
                    assert p is not None, "missing proof111 receipt"
                    assert p["states"] > 0 and p["profiles"] >= p["states"], (s, p)
                    assert (
                        p["probes"] <= 4 * p["states"]
                        and p["screened"] <= p["candidates"]
                    )
                assert z["ec"] == z["rows"] and a[z["best"]] == 0
            rows.append(dict(opening=q, arms=out))
    finally:
        for v in sides.values():
            v.close()
    print(json.dumps(rows, sort_keys=True))


def freeze(name, files):
    write(D / name, dict(files={str(p): sha(p) for p in files}))


def check(name):
    for p, h in read(D / name)["files"].items():
        assert sha(p) == h, p


def run(split):
    check("RUNFREEZE111.json")
    p = read(D / "PLAN111.json")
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
    p = read(D / "PLAN111.json")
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
                        u["profiles"] >= u["states"]
                        and u["probes"] <= 4 * u["states"]
                        and u["screened"] <= u["candidates"]
                    )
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
        rng = random.Random(1119)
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
    write(D / ("SUMMARY_" + split.upper() + "111.json"), rows)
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
