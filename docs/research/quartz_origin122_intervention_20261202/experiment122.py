from checkpoint122 import *
import collections as C, random, math

sys.path.insert(0, str(ROOT / "scripts/p2"))
sys.path.insert(0, str(ROOT / "docs/research/quartz_origin112_incremental_20261202"))
from delta112 import dec, terminal, bits
import p2bench as b

PY = ROOT.parent / "quartz_p2_env_20261201/bin/python"
EV = P2 / "results_p2/exit/exit1.pt"
OLD = RUN121 / "mcts_demo121"
NEW = RUN / "mcts_demo122"
BASEFLAGS = 540057623 + (1 << 31)
FLAGS = {a + "122": BASEFLAGS + (i << 25) for i, a in enumerate("SLRVFDEG")}
SPECS = {
    "X": "X118_t1@32",
    "T": "T120_t1@32",
    **{a: a + "122_t1@32" for a in "SLRVFDEG"},
}
SPECS["TAIL"] = "B5V_t1@16"
SPECS["OPP"] = "A1V_t1@16"
FIXED = tuple("SLRVFDXT")
ARMS = FIXED + tuple("EG")


def prepare():
    for k, v in FLAGS.items():
        b.ARM_BASES[k] = {"meta_cert": v}


def key(h):
    return b.canonical(h[::2], h[1::2])


def plan():
    rng = random.Random(12220261202)
    seen = set()
    sources = {}
    for p in (P111, P112, P113, P114, P115, P116, P117, P118, P119, P120, P121):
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
    for run in (
        RUN111,
        RUN112,
        RUN113,
        RUN114,
        RUN115,
        RUN116,
        RUN117,
        RUN118,
        RUN119,
        RUN120,
        RUN121,
    ):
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
    for split in ("CAUSALDEV", "CAUSALTEST"):
        f = RUN116 / (split + "116.jsonl")
        for l in f.open():
            r = json.loads(l)
            h = r["opening"]["moves"]
            seen.add(key(h))
            for m, t in r["tails"].items():
                hs = h + [int(m)]
                for x in t["moves"]:
                    if len(hs) in (4, 6, 8, 10, 12, 14):
                        seen.add(key(hs))
                    hs.append(x["receipt"]["best"])
        sources[str(f)] = dict(sha=sha(f))
    for split in ("CAUSALDEV", "CAUSALTEST"):
        f = RUN117 / (split + "117.jsonl")
        for l in f.open():
            r = json.loads(l)
            h = r["opening"]["moves"]
            seen.add(key(h))
            for ts in r["tails"].values():
                for m, t in ts.items():
                    hs = h + [int(m)]
                    for x in t["moves"]:
                        if len(hs) in (4, 6, 8, 10, 12, 14):
                            seen.add(key(hs))
                        hs.append(x["receipt"]["best"])
        sources[str(f)] = dict(sha=sha(f))
    for split in ("CAUSALDEV", "CAUSALTEST"):
        f = RUN118 / (split + "118.jsonl")
        for l in f.open():
            r = json.loads(l)
            h = r["opening"]["moves"]
            seen.add(key(h))
            for ts in r["tails"].values():
                for m, t in ts.items():
                    hs = h + [int(m)]
                    for x in t["moves"]:
                        if len(hs) in (4, 6, 8, 10, 12, 14):
                            seen.add(key(hs))
                        hs.append(x["receipt"]["best"])
        sources[str(f)] = dict(sha=sha(f))
    for split in ("CAUSALDEV", "CAUSALTEST"):
        f = RUN119 / (split + "119.jsonl")
        for l in f.open():
            r = json.loads(l)
            h = r["opening"]["moves"]
            seen.add(key(h))
            for ts in r["tails"].values():
                for m, t in ts.items():
                    hs = h + [int(m)]
                    for x in t["moves"]:
                        if len(hs) in (4, 6, 8, 10, 12, 14):
                            seen.add(key(hs))
                        hs.append(x["receipt"]["best"])
        sources[str(f)] = dict(sha=sha(f))
    for split in ("CAUSALDEV", "CAUSALTEST"):
        f = RUN120 / (split + "120.jsonl")
        for l in f.open():
            r = json.loads(l)
            h = r["opening"]["moves"]
            seen.add(key(h))
            for ts in r["tails"].values():
                for m, t in ts.items():
                    hs = h + [int(m)]
                    for x in t["moves"]:
                        if len(hs) in (4, 6, 8, 10, 12, 14):
                            seen.add(key(hs))
                        hs.append(x["receipt"]["best"])
        sources[str(f)] = dict(sha=sha(f))
    for split in ("CAUSALDEV", "CAUSALTEST"):
        f = RUN121 / (split + "121.jsonl")
        for l in f.open():
            r = json.loads(l)
            h = r["opening"]["moves"]
            seen.add(key(h))
            for ts in r["tails"].values():
                for m, t in ts.items():
                    hs = h + [int(m)]
                    for x in t["moves"]:
                        if len(hs) in (4, 6, 8, 10, 12, 14):
                            seen.add(key(hs))
                        hs.append(x["receipt"]["best"])
        sources[str(f)] = dict(sha=sha(f))
    initial = len(seen)
    panels = {}
    for split, depths in (
        ("causaldev", [4, 6, 8, 10, 12, 14] * 8),
        ("causaltest", [4, 6, 8, 10, 12, 14] * 4),
        ("arena", [4] * 16),
        ("transfer", [4] * 8),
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
                if split.startswith("causal"):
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
        p = D / ("OPEN_" + split.upper() + "122.json")
        write(p, dict(openings=rows, seed=12220261202, scope=split, attempts=attempts))
        panels[split] = dict(path=str(p), sha256=sha(p), n=len(rows))
    models = {"X1": {"path": str(EV), "sha256": sha(EV)}}
    for k, v in read(P113 / "TRAINLOCK113.json")["models"].items():
        if k in ("A1_11331", "C3L_11331"):
            models[k] = {"path": v["path"], "sha256": v["sha256"]}
    assert len(models) == 3, models
    write(
        D / "PLAN122.json",
        dict(
            prior_positions=initial,
            sources=sources,
            panels=panels,
            model=models["X1"],
            models=models,
            specs=SPECS,
            arms=ARMS,
            arena=[["E", "T"], ["E", "X"], ["G", "T"], ["G", "X"]],
            transfer=[["E", "T"], ["E", "X"]],
            price=1 / 128,
            proof_price=1 / 4096,
            proof_cap=64,
            opponents=["TAIL", "OPP"],
            scope="fresh D4 strata, complete macro intervention panel, EWM and Gibbs learned before independent test; two fixed tails; exploratory not NI",
        ),
    )


def receipt(z):
    return (z.get("meta") or {}).get("reinvest114")


def decision(z):
    return (receipt(z) or {}).get("decision117")


KINDS = {"X": 6, "T": 11, **{a: 16 + i for i, a in enumerate("SLRVFDEG")}}


def prefix(x, y):
    r, s = receipt(x), receipt(y)
    if not r or not s:
        assert not r and not s
        return
    assert r["steps"][:16] == s["steps"][:16]
    if decision(x) and decision(y):
        assert decision(x)["base"]["arms"] == decision(y)["base"]["arms"]


def audit(z, a):
    assert (
        not z.get("server_restart")
        and z["rows"] == z["ec"]
        and z["rows"] <= 33
        and z["it"] <= 32
    )
    r = receipt(z)
    if (z.get("meta") or {}).get("acted"):
        assert not r and z["rows"] == 0
        return
    assert r and r.get("policy117") and r["policy117"]["kind"] == KINDS[a], (
        "missing intervention122 receipt"
    )
    assert (
        r["paid"] == z["rows"]
        and r["visits"] == z["it"]
        and r["move"] == z["best"]
        and r["visit_cap"] == 32
    )
    assert len(r["steps"]) == r["visits"]
    p = r["initial_paid"]
    ns = C.Counter()
    ws = C.Counter()
    for i, t in enumerate(r["steps"]):
        j = t["arm"]
        assert (
            t["t"] == i
            and t["paid_before"] == p
            and t["nn"] in (0, 1)
            and t["n_before"] == ns[j]
            and abs(t["w_before"] - ws[j]) < 1e-8
            and not t["forced"]
        )
        assert (
            t["n_after"] == ns[j] + 1
            and abs(t["reward"] - (t["w_after"] - ws[j])) < 1e-8
        )
        if t["exact"]:
            assert t["nn"] == 0 and abs(t["reward"] - t["q"]) < 1e-8
        ns[j] += 1
        ws[j] = t["w_after"]
        p += t["nn"]
    assert p == r["paid"]
    d = decision(z)
    if not d:
        assert z["it"] <= 16
        return
    assert d["base"]["at"] == 16 and sum(x["n"] for x in d["base"]["arms"]) == 16
    assert d["action"] in (0, 1, 3) and d["available"][d["action"]]
    if a not in "XT":
        assert d["choice122"] is not None, "missing intervention122 receipt"
        assert d["bin122"] in range(4)
        if a in FIXED:
            assert d["choice122"] == FIXED.index(a)
        actual = FIXED[d["choice122"]]
    else:
        actual = a
    assert len(d["proofs"]) <= 2
    if actual != "L":
        assert z["it"] == 16 and d["base"]["paid"] == z["rows"]
    if actual in "SL":
        assert not d["proofs"]
    assert sum(p["work"]["queries"] for p in d["proofs"]) <= (
        128 if actual in "XT" else 16
    )


def smoke(binary, names):
    import numpy as np, torch

    prepare()
    torch.set_num_threads(1)
    b.RUST_BINARY = str(binary)
    b.MODELS["X1"] = (str(EV), sha(EV))
    sides = {a: b.Side(SPECS[a], "X1") for a in names}
    rows = []
    try:
        for q in read(D / "OPEN_CAUSALDEV122.json")["openings"][:6]:
            board = np.zeros(49, dtype=np.int8)
            for i, m in enumerate(q["moves"]):
                board[m] = 1 if i % 2 == 0 else -1
            out = {a: s.move(board, 1) for a, s in sides.items()}
            for a, z in out.items():
                audit(z, a)
                assert board[z["best"]] == 0
                prefix(out["X"], z)
            rows.append(dict(opening=q, arms=out))
    finally:
        for s in sides.values():
            s.close()
    print(json.dumps(rows, sort_keys=True))


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        plan()
    else:
        smoke(
            OLD if sys.argv[2] == "old" else Path(sys.argv[2]),
            FIXED if len(sys.argv) < 4 else ARMS,
        )
