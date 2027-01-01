from checkpoint127 import *
import collections as C, random, math

sys.path.insert(0, str(ROOT / "scripts/p2"))
sys.path.insert(0, str(ROOT / "docs/research/quartz_origin112_incremental_20261202"))
from delta112 import dec, terminal, bits
import p2bench as b

PY = ROOT.parent / "quartz_p2_env_20261201/bin/python"
EV = P2 / "results_p2/exit/exit1.pt"
OLD = RUN126 / "mcts_demo126"
NEW = RUN / "mcts_demo127"
SPECS = {a: "W124_t1@32" for a in "WHSJKQ"}
SPECS.update(G="FIX_t1@128", V="FIX_t1@128", X="X118_t1@32", A="A1_t1@32")
MODES = {a: 0 for a in SPECS}
TTMODES = dict(W=1, H=1, S=2, J=2, K=3, Q=2, G=1, V=2, X=1, A=1)
HISTORY = set("HJKQGV")
ARMS = tuple("WHSJKQ")


def key(h):
    return b.canonical(h[::2], h[1::2])


def plan():
    rng = random.Random(12720261202)
    seen = set()
    sources = {}
    for p in (
        P111,
        P112,
        P113,
        P114,
        P115,
        P116,
        P117,
        P118,
        P119,
        P120,
        P121,
        P122,
        P123,
        P124,
        P125,
        P126,
    ):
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
        RUN122,
        RUN123,
        RUN124,
        RUN125,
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
    for run, num in ((RUN122, 122), (RUN123, 123), (RUN124, 124), (RUN125, 125)):
        for split in ("CAUSALDEV", "CAUSALTEST"):
            f = run / (split + str(num) + ".jsonl")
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
    for split in ("BEHAVDEV", "BEHAVTEST"):
        f = RUN123 / (split + "123.jsonl")
        for l in f.open():
            r = json.loads(l)
            h = list(map(int, r["opening_id"].split("_")[1:]))
            seen.add(key(h))
            for x in r["moves"]:
                if len(h) in (4, 6, 8, 10, 12, 14):
                    seen.add(key(h))
                h.append(x["best"])
        sources[str(f)] = dict(sha=sha(f))
    for f in sorted(RUN126.glob("arena/*.jsonl")) + sorted(RUN126.glob("dev/*.jsonl")):
        for l in f.open():
            g = json.loads(l)
            h = g["opening"]["moves"].copy()
            for x in g["moves"]:
                if len(h) in (4, 6, 8, 10, 12, 14):
                    seen.add(key(h))
                h.append(x["best"])
        sources[str(f)] = dict(sha=sha(f))
    initial = len(seen)
    panels = {}
    for split, depths in (
        ("dev", [4] * 4),
        ("arena", [4] * 10),
        ("transfer", [4] * 6),
        ("timing", [4] * 6),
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
        p = D / ("OPEN_" + split.upper() + "127.json")
        write(p, dict(openings=rows, seed=12720261202, scope=split, attempts=attempts))
        panels[split] = dict(path=str(p), sha256=sha(p), n=len(rows))
    models = {"X1": {"path": str(EV), "sha256": sha(EV)}}
    for k, v in read(P113 / "TRAINLOCK113.json")["models"].items():
        if k in ("A1_11331", "C3L_11331"):
            models[k] = {"path": v["path"], "sha256": v["sha256"]}
    assert len(models) == 3, models
    write(
        D / "PLAN127.json",
        dict(
            prior_positions=initial,
            sources=sources,
            panels=panels,
            model=models["X1"],
            models=models,
            specs=SPECS,
            arms=ARMS,
            dev=[["S", "W"], ["J", "H"], ["K", "J"], ["Q", "J"]],
            arena=[
                ["H", "W"],
                ["S", "W"],
                ["J", "H"],
                ["K", "J"],
                ["Q", "S"],
                ["Q", "J"],
            ],
            transfer=[["J", "S"], ["K", "J"]],
            timing=[["G", "V"]],
            price=1 / 128,
            proof_price=1 / 4096,
            proof_cap=64,
            opponents=["T", "X"],
            scope="fresh D4 families; all graph variants nonalias until observed; history, graph identity, canonical root order factorial; high-budget G/V root diagnostic only; no NI",
        ),
    )
