from checkpoint117 import *
import collections as C, random, math

sys.path.insert(0, str(ROOT / "scripts/p2"))
sys.path.insert(0, str(ROOT / "docs/research/quartz_origin112_incremental_20261202"))
from delta112 import dec, terminal, bits
import p2bench as b

PY = ROOT.parent / "quartz_p2_env_20261201/bin/python"
EV = P2 / "results_p2/exit/exit1.pt"
OLD = RUN116 / "mcts_demo116"
NEW = RUN / "mcts_demo117"
PREFIT = RUN / "mcts_demo117_prefit"
BASEFLAGS = 3186711 + 536870912
FLAGS = {
    "P117": BASEFLAGS,
    "C117": BASEFLAGS,
    "F117": BASEFLAGS + 134217728,
    "B117": BASEFLAGS + 33554432,
    "A117": BASEFLAGS + 268435456,
}
SPECS = {a: a + "117_t1@" + str(16 if a == "P" else 32) for a in "PCFBA"}
SPECS["TAIL"] = "B5V_t1@16"
SPECS["OPP"] = "A1V_t1@16"
ARMS = ("P", "C", "F", "B")


def prepare():
    for k, v in FLAGS.items():
        b.ARM_BASES[k] = {"meta_cert": v}


def key(h):
    return b.canonical(h[::2], h[1::2])


def plan():
    rng = random.Random(11720261202)
    seen = set()
    sources = {}
    for p in (P111, P112, P113, P114, P115, P116):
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
    for run in (RUN111, RUN112, RUN113, RUN114, RUN115, RUN116):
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
    initial = len(seen)
    panels = {}
    for split, depths in (
        ("causaldev", [4, 6, 8, 10, 12, 14] * 4),
        ("causaltest", [4, 6, 8, 10, 12, 14] * 4),
        ("arena", [4] * 12),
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
        p = D / ("OPEN_" + split.upper() + "117.json")
        write(p, dict(openings=rows, seed=11720261202, scope=split, attempts=attempts))
        panels[split] = dict(path=str(p), sha256=sha(p), n=len(rows))
    write(
        D / "PLAN117.json",
        dict(
            prior_positions=initial,
            sources=sources,
            panels=panels,
            model=dict(path=str(EV), sha256=sha(EV)),
            specs=SPECS,
            arms=ARMS,
            arena=[["A", "P"], ["A", "B"], ["A", "C"], ["B", "P"], ["F", "C"]],
            price=1 / 128,
            proof_price=1 / 4096,
            proof_cap=64,
            opponents=["TAIL", "OPP"],
            ridge=dict(
                diag=[0.25] + [2] * 8,
                features=[
                    "bias",
                    "occupied/49",
                    "paid/17",
                    "visit_gap/16",
                    "known/materialized",
                    "qgap/2",
                    "maxkg2",
                    "focus_available",
                    "proof_available",
                ],
            ),
            scope="depth-stratified unresolved boards, fresh D4 starts and available prior trajectories excluded; same EXIT1, 2 tail regimes, exploratory native arena, not NI",
        ),
    )


def receipt(z):
    return (z.get("meta") or {}).get("reinvest114")


def decision(z):
    return (receipt(z) or {}).get("decision117")


def audit(z, a):
    cap = 16 if a == "P" else 32
    assert (
        not z.get("server_restart")
        and z["rows"] == z["ec"]
        and z["rows"] <= cap + 1
        and z["it"] <= cap
    )
    r = receipt(z)
    if (z.get("meta") or {}).get("acted"):
        assert not r and z["rows"] == 0
        return
    assert r is not None and r.get("policy117") is not None, "missing proof117 receipt"
    assert r["policy117"]["kind"] == {"P": 0, "C": 0, "F": 1, "B": 3, "A": 2}[a]
    assert (
        r["paid"] == z["rows"]
        and r["visits"] == z["it"]
        and r["move"] == z["best"]
        and r["visit_cap"] == cap
    )
    assert len(r["steps"]) == r["visits"]
    p = r["initial_paid"]
    ns = C.Counter()
    ws = C.Counter()
    paid = C.Counter()
    for i, t in enumerate(r["steps"]):
        j = t["arm"]
        assert (
            t["t"] == i
            and t["paid_before"] == p
            and t["nn"] in (0, 1)
            and t["n_before"] == ns[j]
            and abs(t["w_before"] - ws[j]) < 1e-8
        )
        assert (
            t["n_after"] == ns[j] + 1
            and abs(t["reward"] - (t["w_after"] - ws[j])) < 1e-8
        )
        if t["exact"]:
            assert t["nn"] == 0 and abs(t["reward"] - t["q"]) < 1e-8
        ns[j] += 1
        ws[j] = t["w_after"]
        paid[j] += t["nn"]
        p += t["nn"]
    assert p == r["paid"]
    d = r.get("decision117")
    if not d:
        assert r["visits"] <= 16 and not any(t["forced"] for t in r["steps"])
        return
    assert d["available"][d["action"]] and d["available"][0] and d["available"][1]
    assert sum(x["n"] for x in d["base"]["arms"]) == 16
    assert d["available"][2] == (d["base"]["focus"] is not None) and d["available"][
        3
    ] == bool(d["candidates"])
    assert len(d["features"]) == 9 and d["base"]["at"] == 16
    assert (
        len(d["proofs"]) <= 2 and sum(x["work"]["queries"] for x in d["proofs"]) <= 128
    )
    if d["action"] == 3:
        assert r["visits"] == 16 and r["reason"] == "proof117" and d["proofs"]
    else:
        assert not d["proofs"]
    for t in r["steps"]:
        if t["forced"]:
            assert (
                d["action"] == 2
                and t["t"] in (16, 17)
                and t["arm"] == d["base"]["focus"]
                and not t["exact"]
            )
    if a == "A" and d["action"] == 0:
        assert r["reason"] == "adaptive117_stop"


def prefix(x, y):
    x, y = receipt(x), receipt(y)
    if not x or not y:
        return
    for a, b in zip(x["steps"][:16], y["steps"][:16]):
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
            assert a[k] == b[k]


def smoke(binary):
    import numpy as np, torch

    prepare()
    torch.set_num_threads(1)
    b.RUST_BINARY = str(binary)
    b.MODELS["X1"] = (str(EV), sha(EV))
    sides = {a: b.Side(SPECS[a], "X1") for a in ARMS}
    rows = []
    try:
        for q in read(D / "OPEN_CAUSALDEV117.json")["openings"][:6]:
            board = np.zeros(49, dtype=np.int8)
            for i, m in enumerate(q["moves"]):
                board[m] = 1 if i % 2 == 0 else -1
            out = {a: s.move(board, 1) for a, s in sides.items()}
            for a, z in out.items():
                audit(z, a)
                assert board[z["best"]] == 0
                prefix(out["P"], z)
            assert out["B"]["ec"] == out["P"]["ec"]
            rows.append(dict(opening=q, arms=out))
    finally:
        for s in sides.values():
            s.close()
    print(json.dumps(rows, sort_keys=True))


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        plan()
    else:
        smoke(OLD if sys.argv[2] == "old" else Path(sys.argv[2]))
