from checkpoint116 import *
import experiment116 as ex, tail116 as tail
import collections as C, random


def run():
    p = read(D / "PLAN116.json")
    panel = p["panels"]["arena"]
    assert sha(panel["path"]) == panel["sha256"] and sha(ex.EV) == p["model"]["sha256"]
    env = os.environ.copy()
    env.update(
        P2_RUST_BINARY=str(ex.NEW),
        QUARTZ_NO_COMPILE="1",
        QUARTZ_DISABLE_NN_CACHE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    for a, b in p["arena"]:
        f = RUN / "arena" / (a + "__" + b + ".jsonl")
        f.parent.mkdir(exist_ok=True)
        assert not f.exists()
        cmd = [
            str(ex.PY),
            str(ROOT / "scripts/p2/p2bench.py"),
            "--x",
            ex.SPECS[a],
            "--y",
            ex.SPECS[b],
            "--models",
            "X1=" + str(ex.EV),
            "--openings-file",
            panel["path"],
            "--workers",
            "2",
            "--block",
            "4",
            "--out",
            str(f),
        ]
        with f.with_suffix(".log").open("w") as o:
            r = subprocess.run(
                cmd, cwd=ROOT, env=env, stdout=o, stderr=subprocess.STDOUT
            )
        assert r.returncode == 0, f.with_suffix(".log").read_text()[-3000:]
        print("ARENA116", a, b, sum(1 for _ in f.open()), flush=True)
    return summarize()


def summarize():
    p = read(D / "PLAN116.json")
    panel = p["panels"]["arena"]
    ids = {x["opening_id"] for x in read(panel["path"])["openings"]}
    out = {}
    for a, b in p["arena"]:
        f = RUN / "arena" / (a + "__" + b + ".jsonl")
        rows = [json.loads(l) for l in f.open()]
        m = read(f.with_suffix(".manifest.json"))
        assert (
            m["binary_sha256"] == sha(ex.NEW)
            and m["openings_file_sha256"] == panel["sha256"]
        )
        assert len(rows) == 2 * len(ids) and {
            (g["opening_id"], g["x_black"]) for g in rows
        } == {(i, c) for i in ids for c in (True, False)}
        counts = {s: C.Counter() for s in ("X", "Y")}
        for g in rows:
            board = [0] * 49
            pl = 1
            for mv in map(int, g["opening_id"].split("_")[1:]):
                board[mv] = pl
                pl = -pl
            own = {s: C.Counter() for s in ("X", "Y")}
            win = 0
            for i, z in enumerate(g["moves"]):
                alias = a if z["side"] == "X" else b
                assert z["side"] == ("X" if (pl == 1) == g["x_black"] else "Y")
                mv = z["best"]
                assert 0 <= mv < 49 and not board[mv] and not z.get("illegal")
                r = ex.audit(z, alias)
                w = own[z["side"]]
                w.update(
                    moves=1,
                    ec=z["rows"],
                    cpu=z["srv_cpu_ms"] + z["py_cpu_ms"],
                    wall=z["wall_ms"],
                    visits=z["it"],
                )
                if r:
                    tail.features(z, sum(v != 0 for v in board))
                    w["receipts"] += 1
                    w["steps"] += len(r["steps"])
                    w["forced"] += sum(t["forced"] for t in r["steps"])
                    if alias == "A":
                        d = r.get("decision116")
                        w["action_" + ("PCF"[d["action"]] if d else "P")] += 1
                else:
                    w["root_certs"] += 1
                board[mv] = pl
                if ex.b.winner_after(board, mv, pl):
                    win = pl
                    assert i == len(g["moves"]) - 1
                    break
                pl = -pl
            assert win or all(board)
            assert g["x_score"] == (
                0.5 if not win else float((win == 1) == g["x_black"])
            )
            for s in own:
                assert (
                    own[s]["moves"] == g["agg"][s]["moves"]
                    and own[s]["ec"] == g["agg"][s]["rows"] == g["agg"][s]["ec"]
                )
                counts[s].update(own[s])
        X, Y = counts.values()
        score = sum(g["x_score"] for g in rows) / len(rows)

        def ratio(k):
            return (X[k] / X["moves"]) / (Y[k] / Y["moves"])

        groups = C.defaultdict(list)
        for g in rows:
            groups[g["opening_id"]].append(g)
        vals = list(groups.values())
        rng = random.Random(11699)
        ss = []
        rs = []
        for _ in range(2000):
            z = [g for _ in vals for g in rng.choice(vals)]
            ss.append(sum(g["x_score"] for g in z) / len(z))
            c = {
                s: (
                    sum(g["agg"][s]["rows"] for g in z),
                    sum(g["agg"][s]["moves"] for g in z),
                )
                for s in ("X", "Y")
            }
            if c["Y"][0] and c["X"][1] and c["Y"][1]:
                rs.append((c["X"][0] / c["X"][1]) / (c["Y"][0] / c["Y"][1]))

        def ci(x):
            x = sorted(x)
            return (
                [x[int(len(x) * 0.025)], x[min(len(x) - 1, int(len(x) * 0.975))]]
                if x
                else None
            )

        out[a + "__" + b] = dict(
            games=len(rows),
            score=score,
            score_ci=ci(ss),
            ec_ratio=ratio("ec"),
            ec_ratio_ci=ci(rs),
            cpu_ratio=ratio("cpu"),
            wall_ratio=ratio("wall"),
            counts={s: dict(v) for s, v in counts.items()},
            sha=sha(f),
            scope="paired exploratory, no NI",
        )
    write(D / "SUMMARY_ARENA116.json", out)
    return out
