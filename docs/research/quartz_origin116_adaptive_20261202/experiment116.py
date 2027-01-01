from checkpoint116 import *
import collections as C, random, math

sys.path.insert(0, str(ROOT / "scripts/p2"))
sys.path.insert(0, str(ROOT / "docs/research/quartz_origin112_incremental_20261202"))
from delta112 import dec, terminal, bits
import p2bench as b

PY = ROOT.parent / "quartz_p2_env_20261201/bin/python"
EV = P2 / "results_p2/exit/exit1.pt"
OLD = RUN115 / "mcts_demo115"
NEW = RUN / "mcts_demo116"
PREFIT = RUN / "mcts_demo116_prefit"
BASEFLAGS = 3186711 + 16777216
FLAGS = {
    "P116": BASEFLAGS,
    "C116": BASEFLAGS,
    "F116": BASEFLAGS + 134217728,
    "A116": BASEFLAGS + 268435456,
    "R116": BASEFLAGS + 33554432,
    "U116": BASEFLAGS + 33554432 + 67108864,
}
SPECS = {
    a: a + "116_t1@" + str(16 if a == "P" else 32)
    for a in ("P", "C", "F", "A", "R", "U")
}
SPECS["TAIL"] = "B5V_t1@16"
ARMS = ("P", "C", "F", "R", "U")


def prepare():
    for k, v in FLAGS.items():
        b.ARM_BASES[k] = {"meta_cert": v}


def key(h):
    return b.canonical(h[::2], h[1::2])


def plan():
    rng = random.Random(11620261202)
    seen = set()
    sources = {}
    for p in (P111, P112, P113, P114, P115):
        n = int(p.name.split("origin")[1][:3])
        for v in read(p / f"PLAN{n}.json")["panels"].values():
            for x in read(v["path"])["openings"]:
                seen.add(key(x["moves"]))
    # Exact prior P2 available four-stone starts, reuse source from PLAN115.
    for name in read(P115 / "PLAN115.json")["sources"]:
        if not name.startswith(str(P2 / "results_p2")):
            continue
        f = Path(name)
        if not f.is_file():
            continue
        count = 0
        for l in f.open():
            if not l.strip():
                continue
            g = json.loads(l)
            oid = g.get("opening_id", "")
            if not oid.startswith(("O2_", "O4_")):
                continue
            h = list(map(int, oid.split("_")[1:]))
            ms = g.get("moves") or []
            if len(h) < 4:
                h += [x["best"] for x in ms[: 4 - len(h)]]
            if len(h) == 4 and len(set(h)) == 4:
                seen.add(key(h))
                count += 1
        if count:
            sources[str(f)] = dict(sha=sha(f), count=count)
    for q in read(P2D / "heldout_openings.json")["openings"]:
        seen.add(key(q["moves"]))
    # Deep state exclusion from actual prior core trajectories (not all P2).
    for run in (RUN111, RUN112, RUN113, RUN114, RUN115):
        for f in sorted(run.glob("dev/*.jsonl")) + sorted(run.glob("arena/*.jsonl")):
            count = 0
            for l in f.open():
                g = json.loads(l)
                h = list(map(int, g["opening_id"].split("_")[1:]))
                for z in g["moves"]:
                    if len(h) in (4, 6, 8, 10, 12, 14):
                        seen.add(key(h))
                        count += 1
                    h.append(z["best"])
            sources[str(f)] = dict(sha=sha(f), count=count)
    for s in ("CAUSALDEV115", "CAUSALTEST115"):
        f = RUN115 / (s + ".jsonl")
        count = 0
        for l in f.open():
            r = json.loads(l)
            h = r["opening"]["moves"]
            seen.add(key(h))
            count += 1
            for m, t in r["tails"].items():
                hs = h + [int(m)]
                for x in t["moves"]:
                    if len(hs) in (4, 6, 8, 10, 12, 14):
                        seen.add(key(hs))
                        count += 1
                    hs.append(x["receipt"]["best"])
        sources[str(f)] = dict(sha=sha(f), count=count)
    initial = len(seen)
    panels = {}
    for split, depths in (
        ("causaldev", [4, 6, 8, 10, 12, 14] * 6),
        ("causaltest", [4, 6, 8, 10, 12, 14] * 4),
        ("arena", [4] * 16),
    ):
        rows = []
        attempts = 0
        for n in depths:
            while True:
                attempts += 1
                h = rng.sample(range(49), n)
                a, c = key(h)
                if (a, c) in seen:
                    continue
                h = [m for pair in zip(a, c) for m in pair]
                aa = sum(1 << i for i in a)
                bb = sum(1 << i for i in c)
                if terminal(aa, bb, 7, 4) is not None:
                    continue
                if split != "arena":
                    if dec(aa, bb, 7, 4, 49)[0] is not None:
                        continue
                    vals = [
                        terminal(bb, aa | m, 7, 4)
                        if terminal(bb, aa | m, 7, 4) is not None
                        else dec(bb, aa | m, 7, 4, 49)[0]
                        for m in bits(((1 << 49) - 1) ^ (aa | bb))
                    ]
                    if -1 in vals or vals.count(None) < 2:
                        continue
                seen.add((a, c))
                break
            rows.append(
                dict(
                    opening_id="O" + str(n) + "_" + "_".join(f"{i:02}" for i in h),
                    moves=h,
                    split=split,
                    sha=hashlib.sha256(json.dumps((a, c)).encode()).hexdigest()[:16],
                    depth=n,
                )
            )
        p = D / ("OPEN_" + split.upper() + "116.json")
        write(p, dict(openings=rows, seed=11620261202, scope=split, attempts=attempts))
        panels[split] = dict(path=str(p), sha256=sha(p), n=len(rows))
    write(
        D / "PLAN116.json",
        dict(
            prior_positions=initial,
            sources=sources,
            panels=panels,
            model=dict(path=str(EV), sha256=sha(EV)),
            specs=SPECS,
            arms=ARMS,
            arena=[["A", "P"], ["A", "C"], ["A", "F"], ["R", "U"], ["C", "R"]],
            price=1 / 128,
            ridge=dict(
                diag=[0.25, 2, 2, 2, 2, 2, 2],
                features=[
                    "bias",
                    "occupied/49",
                    "paid/17",
                    "visit_gap/16",
                    "known/materialized",
                    "qgap/2",
                    "maxkg2",
                ],
            ),
            scope="deep stratified nonterminal unresolved root bank, not population sample; D4 starts plus prior core trajectories excluded, not all historic deeper states; same EXIT1, fixed tail, exploratory actual native arena",
        ),
    )


def receipt(z):
    return (z.get("meta") or {}).get("reinvest114")


def audit(z, alias, require=True):
    r = receipt(z)
    cap = 16 if alias == "P" else 32
    assert (
        not z.get("server_restart")
        and z["rows"] == z["ec"]
        and z["ec"] <= cap + 1
        and z["it"] <= cap
    )
    if (z.get("meta") or {}).get("acted"):
        assert z["ec"] == 0 and r is None
        return None
    assert r is not None and r.get("policy116") is not None, (
        "missing adaptive116 receipt"
    )
    p = r["policy116"]
    assert p["kind"] == {"P": 0, "C": 0, "F": 1, "A": 2, "R": 3, "U": 4}[alias]
    assert (
        r["cap"] == cap + 1
        and r["visit_cap"] == cap
        and r["move"] == z["best"]
        and r["paid"] == z["rows"]
        and r["visits"] == z["it"]
    )
    assert len(r["steps"]) == r["visits"]
    if r["reason"] == "adaptive_stop":
        assert alias == "A" and r["visits"] == 16
    if alias in ("R", "U"):
        assert r["reason"] not in ("exact_win", "all_exact")
    c = r["initial_paid"]
    prior = {}
    paid = {}
    forced = 0
    for i, t in enumerate(r["steps"]):
        assert t["t"] == i and t["paid_before"] == c and t["nn"] in (0, 1)
        j = t["arm"]
        n, w = prior.get(j, (0, 0.0))
        assert (
            n == t["n_before"]
            and abs(w - t["w_before"]) < 1e-8
            and t["n_after"] == n + 1
        )
        assert (
            abs(t["reward"] - (t["w_after"] - w)) < 1e-8 and abs(t["reward"]) <= 1.00001
        )
        assert abs(t["cost_est"] - (paid.get(j, 0) + 1) / (n + 2)) < 1e-12
        if t["exact"]:
            assert t["nn"] == 0 and abs(t["reward"] - t["q"]) < 1e-8
        if t["forced"]:
            assert alias in ("A", "F") and i in (16, 17) and not t["exact"]
            forced += 1
        prior[j] = (t["n_after"], t["w_after"])
        paid[j] = paid.get(j, 0) + t["nn"]
        c += t["nn"]
    assert c == r["paid"] and forced <= 2
    d = r.get("decision116")
    if d is not None:
        assert len(d["features"]) == 7 and d["at"] == 16
        assert d["action"] in (0, 1, 2)
        assert d["action"] == 2 or forced == 0
        if alias == "P":
            assert d["action"] == 0
        if alias == "F":
            assert d["action"] == 2
        if alias in ("C", "R", "U"):
            assert d["action"] == 1
        if forced:
            assert all(t["arm"] == d["focus"] for t in r["steps"] if t["forced"])
    else:
        assert (
            not forced
            and r["visits"] < 16
            or (r["reason"] in ("exact_win", "all_exact", "no_edges") and not forced)
        )
    return r


def prefix(u, v):
    if not u or not v:
        return
    for a, c in zip(u["steps"], v["steps"]):
        for k in (
            "arm",
            "move_idx",
            "n_before",
            "n_after",
            "w_before",
            "w_after",
            "reward",
            "nn",
        ):
            assert a[k] == c[k], (k, a, c)


def smoke(binary):
    import numpy as np, torch

    prepare()
    torch.set_num_threads(1)
    b.RUST_BINARY = str(binary)
    b.MODELS["X1"] = (str(EV), sha(EV))
    sides = {a: b.Side(SPECS[a], "X1") for a in ARMS}
    rows = []
    try:
        for o in read(D / "OPEN_CAUSALDEV116.json")["openings"][:6]:
            board = np.zeros(49, dtype=np.int8)
            for i, m in enumerate(o["moves"]):
                board[m] = 1 if i % 2 == 0 else -1
            out = {a: s.move(board, 1) for a, s in sides.items()}
            for a, z in out.items():
                if not (z.get("meta") or {}).get("acted"):
                    assert (receipt(z) or {}).get("policy116") is not None, (
                        "missing adaptive116 receipt"
                    )
                audit(z, a)
                assert board[z["best"]] == 0
            for a, c in (("P", "C"), ("C", "R"), ("R", "U")):
                prefix(receipt(out[a]), receipt(out[c]))
            u, v = receipt(out["P"]), receipt(out["F"])
            if u and v:
                prefix(u, v)
            assert out["R"]["rows"] == out["U"]["rows"]
            rows.append(dict(opening=o, arms=out))
    finally:
        for s in sides.values():
            s.close()
    print(json.dumps(rows, sort_keys=True))


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        plan()
    elif sys.argv[1] == "smoke":
        smoke(OLD if sys.argv[2] == "old" else Path(sys.argv[2]))
