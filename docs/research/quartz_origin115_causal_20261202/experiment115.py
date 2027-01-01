from checkpoint115 import *
import random, gzip, collections as C

sys.path.insert(0, str(ROOT / "scripts/p2"))
import p2bench as b

PY = ROOT.parent / "quartz_p2_env_20261201/bin/python"
EV = P2 / "results_p2/exit/exit1.pt"
OLD = RUN114 / "mcts_demo114"
NEW = RUN / "mcts_demo115"
BASEFLAGS = 40983 + 1048576
FLAGS = {
    "F0": BASEFLAGS + 2097152 + 4194304,
    "F1": BASEFLAGS + 2097152,
    "N0": BASEFLAGS + 4194304,
    "N1": BASEFLAGS,
    "PF": BASEFLAGS + 2097152 + 8388608,
    "PN": BASEFLAGS + 8388608,
}
SPECS = {a: a + "_t1@" + str(32 if a in ("F0", "F1", "PF") else 16) for a in FLAGS}
SPECS["PREFIX"] = "F1_t1@16"
SPECS["TAIL"] = "B5V_t1@16"
BUDGET = {a: (32 if a in ("F0", "F1", "PF") else 16) for a in FLAGS}
BUDGET["PREFIX"] = 16
FIXED = {"F0", "F1", "PF", "PREFIX"}
RAW = {"F0", "N0"}
PRUNE = {"PF", "PN"}


def prepare():
    for m, f in FLAGS.items():
        b.ARM_BASES[m] = {"meta_cert": f}


def plan():
    rng = random.Random(11520261202)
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
    for v in read(P113 / "PLAN113.json")["panels"].values():
        for q in read(v["path"])["openings"]:
            h = q["moves"]
            seen.add(b.canonical(h[::2], h[1::2]))
    for f in sorted(RUN113.glob("*/*.jsonl")):
        sources[str(f)] = dict(sha256=sha(f), games=sum(1 for _ in f.open()))
    for v in read(P114 / "PLAN114.json")["panels"].values():
        for q in read(v["path"])["openings"]:
            h = q["moves"]
            seen.add(b.canonical(h[::2], h[1::2]))
    for f in sorted(RUN114.glob("*/*.jsonl")):
        sources[str(f)] = dict(sha256=sha(f), games=sum(1 for _ in f.open()))
    initial = len(seen)
    panels = {}
    for split, n in [("dev", 12), ("arena", 20), ("causaldev", 16), ("causaltest", 16)]:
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
        p = D / ("OPEN_" + split.upper() + "115.json")
        write(p, dict(openings=rows, seed=11520261202, scope=split))
        panels[split] = dict(path=str(p), sha256=sha(p), n=n)
    models = {"X1": {"path": str(EV), "sha256": sha(EV)}}
    write(
        D / "PLAN115.json",
        dict(
            prior_positions=initial,
            source_games=games,
            sources=sources,
            panels=panels,
            models=models,
            specs=SPECS,
            dev=[
                ["F1", "F0"],
                ["N1", "N0"],
                ["N0", "F0"],
                ["N1", "F1"],
                ["PF", "F1"],
                ["PN", "N1"],
            ],
            arena=[
                ["F1", "F0"],
                ["N1", "N0"],
                ["N0", "F0"],
                ["N1", "F1"],
                ["PF", "F1"],
                ["PN", "N1"],
            ],
            causal_arms=["PREFIX", "F0", "F1", "N0", "N1", "PF", "PN"],
            budget=dict(nn=16, visits=32, visit_multiplier=4, serial=True),
            price=1 / 128,
            workers=2,
            block=4,
            scope="exploratory same-B5 factorial and root causal interventions, fresh four-stone families, fixed common tail, no NI or N1 generalization",
        ),
    )


def audit_receipt(z, alias):
    if alias not in BUDGET:
        return None
    cap = BUDGET[alias]
    m = z.get("meta") or {}
    r = m.get("reinvest114")
    fixed = alias in FIXED
    raw = alias in RAW
    prune = alias in PRUNE
    assert (
        z["ec"] == z["rows"]
        and z["ec"] <= cap + int(fixed)
        and z["it"] <= (cap if fixed else 4 * cap)
    )
    if m.get("acted"):
        assert z["ec"] == 0 and r is None
        return None
    assert r is not None and r.get("policy115") is not None, "missing causal115 receipt"
    p = r["policy115"]
    assert (p["fixed"], p["raw"], p["prune"]) == (fixed, raw, prune)
    assert r["cap"] == cap + int(fixed) and r["visit_cap"] == (
        cap if fixed else 4 * cap
    )
    assert r["paid"] == z["ec"] and r["visits"] == z["it"] and r["move"] == z["best"]
    assert r["reason"] in ("nn_cap", "visit_cap", "exact_win", "all_exact", "no_edges")
    if raw:
        assert r["reason"] not in ("exact_win", "all_exact")
    if fixed:
        assert r["reason"] != "nn_cap"
    if r["reason"] == "nn_cap":
        assert r["paid"] == r["cap"]
    if r["reason"] == "visit_cap":
        assert r["visits"] == r["visit_cap"]
    assert len(r["steps"]) == r["visits"]
    c = r["initial_paid"]
    prior = {}
    paid = {}
    for i, t in enumerate(r["steps"]):
        assert (
            t["t"] == i
            and t["paid_before"] == c
            and t["nn"] in (0, 1)
            and not t["forced"]
        )
        assert t["n_after"] == t["n_before"] + 1 and abs(t["reward"]) <= 1.00001
        assert abs(t["reward"] - (t["w_after"] - t["w_before"])) < 1e-8
        j = t["arm"]
        n, w = prior.get(j, (0, 0.0))
        assert n == t["n_before"] and abs(w - t["w_before"]) < 1e-8
        assert abs(t["cost_est"] - (paid.get(j, 0) + 1) / (n + 2)) < 1e-12
        if prune and t["eligible_nonloss115"]:
            assert not (t["exact"] and t["q"] == -1)
        if t["exact"]:
            assert t["nn"] == 0 and abs(t["reward"] - t["q"]) < 1e-8
        prior[j] = (t["n_after"], t["w_after"])
        paid[j] = paid.get(j, 0) + t["nn"]
        c += t["nn"]
    assert c == r["paid"]
    return r


def smoke(binary):
    import numpy as np, torch

    prepare()
    torch.set_num_threads(1)
    b.RUST_BINARY = str(binary)
    b.MODELS["X1"] = (str(EV), sha(EV))
    op = read(D / "OPEN_DEV115.json")["openings"]
    names = tuple(FLAGS) + ("PREFIX",)
    sides = {s: b.Side(SPECS[s], "X1") for s in names}
    rows = []
    try:
        for q in op[:8]:
            a = np.zeros(49, dtype=np.int8)
            for i, m in enumerate(q["moves"]):
                a[m] = 1 if i % 2 == 0 else -1
            out = {s: v.move(a, 1) for s, v in sides.items()}
            for s, z in out.items():
                if not (z.get("meta") or {}).get("acted"):
                    assert (z.get("meta") or {}).get("reinvest114", {}).get(
                        "policy115"
                    ) is not None, "missing causal115 receipt"
                audit_receipt(z, s)
                assert z["ec"] == z["rows"] and a[z["best"]] == 0
            for x, y in (("F0", "F1"), ("N0", "N1"), ("PREFIX", "F1"), ("F1", "N1")):
                u = (out[x].get("meta") or {}).get("reinvest114")
                v = (out[y].get("meta") or {}).get("reinvest114")
                if u and v:
                    assert_prefix(u, v)
            rows.append(dict(opening=q, arms=out))
    finally:
        for v in sides.values():
            v.close()
    print(json.dumps(rows, sort_keys=True))


def assert_prefix(u, v):
    # Recommendation fields may change with readout, but selections, signed
    # backup and costs on the common actual path must match.
    for a, b in zip(u["steps"], v["steps"]):
        for k in (
            "arm",
            "move_idx",
            "n_before",
            "n_after",
            "w_before",
            "w_after",
            "nn",
            "reward",
        ):
            assert a[k] == b[k], (k, a, b)


def freeze(name, files):
    write(D / name, dict(files={str(p): sha(p) for p in files}))


def check(name):
    for p, h in read(D / name)["files"].items():
        assert sha(p) == h, p


def run(split, model="X1"):
    check("RUNFREEZE115.json")
    p = read(D / "PLAN115.json")
    m = p["models"][model]
    assert sha(m["path"]) == m["sha256"]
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
        out = (
            RUN
            / split
            / ((model + "_" if split == "transfer" else "") + x + "__" + y + ".jsonl")
        )
        out.parent.mkdir(exist_ok=True)
        assert not out.exists()
        args = [
            str(PY),
            str(ROOT / "scripts/p2/p2bench.py"),
            "--x",
            SPECS[x],
            "--y",
            SPECS[y],
            "--models",
            model + "=" + m["path"],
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
        print(split, model, x, y, len(lines), flush=True)


def summarize(split, model="X1"):
    p = read(D / "PLAN115.json")
    rows = {}
    panel = read(Path(p["panels"][split]["path"]))["openings"]
    ids = {x["opening_id"] for x in panel}
    for x, y in p[split]:
        f = (
            RUN
            / split
            / ((model + "_" if split == "transfer" else "") + x + "__" + y + ".jsonl")
        )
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
                alias = x if s == "X" else y
                r = audit_receipt(z, alias)
                if r is not None:
                    w.update(
                        searches=1,
                        paid_steps=sum(t["nn"] for t in r["steps"]),
                        free_steps=sum(1 - t["nn"] for t in r["steps"]),
                        repeat_loss=sum(
                            t["exact"] and t["q"] == -1 and t["n_before"] > 0
                            for t in r["steps"]
                        ),
                        loss_steps=sum(t["exact"] and t["q"] == -1 for t in r["steps"]),
                        eligible_steps=sum(
                            t["eligible_nonloss115"] for t in r["steps"]
                        ),
                        nn_cap_stops=int(r["reason"] == "nn_cap"),
                        visit_cap_stops=int(r["reason"] == "visit_cap"),
                        exact_stops=int(r["reason"] in ("exact_win", "all_exact")),
                    )
                elif alias in BUDGET:
                    w.update(root_cert_stops=1)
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
        rng = random.Random(1159)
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
    write(
        D
        / (
            "SUMMARY_"
            + split.upper()
            + ("_" + model if split == "transfer" else "")
            + "115.json"
        ),
        rows,
    )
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
