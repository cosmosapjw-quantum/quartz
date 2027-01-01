"""Actual reached-state interventions, full future baseline costs, independent proof replay."""

from checkpoint123 import *
import experiment123 as ex

sys.path.insert(0, str(P122))
import panel122 as prev
from math120 import recommendation, INF
from fractions import Fraction as F
import collections as C, random, math

PRICE = F(1, 128)
PROOF = F(1, 4096)
OPPONENTS = ("T", "X")
FIXED = ex.FIXED
ROUTES = {26: ("R", "F", "D"), 27: ("V", "U", "J")}


def queries(z):
    return prev.queries(z)


def first_bin(z):
    d = ex.decision(z)
    return (
        0
        if not d
        else 2 * int(d["base"]["features"][4] > 0)
        + int(d["base"]["features"][3] > 0.125)
    )


def postbin(z):
    d = ex.decision(z)
    ps = (d or {}).get("proofs", [])
    if not ps:
        return None
    s = ps[0]["slices119"][0]
    l, u = s["interval"]
    need = s["work_after120"][int(s["goal"] == -1)]
    return l + 3 if l == u else int(0 < need <= 8)


def eff(z, alias, model=None):
    if alias not in "BH":
        return alias
    d = ex.decision(z)
    if not d:
        return "T"
    m = model or read(D / "MODEL123.json")
    k = first_bin(z)
    a = "TSPQ"[m["first"][int(alias == "H")][k]]
    assert d["choice123"] == ex.KINDS[a] and d["bin123"] == k
    return a


def features(z, board, pl, alias, model=None):
    d = ex.decision(z)
    r = ex.receipt(z)
    if not d:
        return
    actual = eff(z, alias, model)
    if alias in "BH":
        assert d["bin123"] == first_bin(z)
    if actual in "RVFDXT" or alias == "S":
        prev.features(z, board, pl, actual)
        return
    b = d["base"]
    arms = b["arms"]
    assert b["legal"] == sum(x == 0 for x in board)
    inc = recommendation(arms)
    assert inc == d["incumbent119"]
    if actual == "S":
        assert d["action"] == 0 and not d["proofs"] and r["recommended_idx"] == inc
        return
    k = ex.KINDS[actual]
    assert d["choice123"] == k and d["polarity118"] == k and d["bin123"] == first_bin(z)
    cand = sorted(
        (i for i, t in enumerate(arms[: b["visible"]]) if t["exact"] is None),
        key=lambda i: (arms[i]["n"], i),
        reverse=True,
    )
    if actual == "P":
        if inc in cand:
            j = cand.index(inc)
            cand[0], cand[j] = cand[j], cand[0]
        cand = cand[:2]
    else:
        rival = next((i for i in cand if i != inc), None)
        cand = ([rival] if rival is not None else []) + ([inc] if inc in cand else [])
    assert cand == d["candidates"]
    rival = next((i for i in cand if i != inc), None)
    g = 1 if actual == "P" else -1
    i = inc if g == 1 and inc in cand else rival if g == -1 else None
    other = rival if g == 1 else inc if inc in cand else None
    assert d["action"] == (3 if i is not None else 0)
    ps = d["proofs"]
    s2 = d["second123"]
    if i is None:
        assert not ps and s2 is None and r["recommended_idx"] == inc
        return
    assert ps and s2 and ps[0]["index"] == i
    s = ps[0]["slices119"][0]
    bounds = s["interval"]
    w = s["work_after120"]
    need = w[int(g == -1)]
    avail = [
        True,
        bounds[0] != bounds[1] and 0 < need < INF,
        other is not None and bounds != [1, 1],
    ]
    kbin = postbin(z)
    action = (
        1
        if actual == "U"
        else 2
        if actual == "J"
        else (model or read(D / "MODEL123.json"))["second"][int(actual == "Q")][kbin]
    )
    if not avail[action]:
        action = 0
    assert s2 == dict(
        bin=kbin, first_kind=k, interval=bounds, work=w, available=avail, action=action
    )
    aa = sum(1 << j for j, x in enumerate(board) if x == pl)
    bb = sum(1 << j for j, x in enumerate(board) if x == -pl)
    m = ps[0]["move_idx"]
    assert not board[m]
    moves = {t["arm"]: t["move_idx"] for t in r["steps"]}
    assert i not in moves or moves[i] == m
    prev.proof_replay(ps[0], aa, bb, i, m, g, 2 if action == 1 else 1, 0)
    assert len(ps) == 1 + int(action == 2)
    if action == 2:
        m = ps[1]["move_idx"]
        assert not board[m] and (other not in moves or moves[other] == m)
        prev.proof_replay(ps[1], aa, bb, other, m, -g, 1, 1)
    h = [dict(t) for t in arms]
    for p in ps:
        if p["value"] is not None:
            h[p["index"]]["exact"] = p["value"]
    idx = recommendation(h)
    assert r["recommended_idx"] == idx
    if idx in moves:
        assert z["best"] == moves[idx]


def selected_fixed(row, a, model=None):
    m = model or read(D / "MODEL123.json")
    z = row["arms"][a] if a in row["arms"] else row["arms"]["S"]
    a = (
        eff(z, a, m)
        if a in row["arms"]
        else ("TSPQ"[m["first"][int(a == "H")][first_bin(z)]] if a in "BH" else a)
    )
    if a not in "PQ":
        return a
    f = "R" if a == "P" else "V"
    k = postbin(row["arms"][f])
    return f if k is None else ROUTES[ex.KINDS[a]][m["second"][int(a == "Q")][k]]


def first_slice(z):
    ps = (ex.decision(z) or {}).get("proofs", [])
    if not ps:
        return None
    s = ps[0]["slices119"][0]
    return ps[0]["index"], ps[0]["move_idx"], s, ps[0]["trace120"][: s["paid"]]


def common(row, names, model=None):
    zs = row["arms"]
    for z in zs.values():
        ex.prefix(zs["S"], z)
        assert zs["S"]["rows"] == z["rows"]
    assert first_slice(zs["R"]) == first_slice(zs["F"]) == first_slice(zs["D"])
    assert first_slice(zs["V"]) == first_slice(zs["U"]) == first_slice(zs["J"])
    for a in "PQBH":
        if a in names:
            fixed = selected_fixed(row, a, model)
            assert prev.sem(zs[a]) == prev.sem(zs[fixed]), (
                a,
                fixed,
                row["opening"]["sha"],
            )


def tail(board, first, own, opp):
    b = board.copy()
    assert b[first] == 0
    b[first] = 1
    moves = []
    win = 1 if ex.b.winner_after(b, first, 1) else 0
    while not win and any(v == 0 for v in b):
        pl = 1 if len(moves) % 2 == 1 else -1
        z = (own if pl == 1 else opp).move(b, pl)
        m = z["best"]
        assert (
            0 <= m < 49
            and not b[m]
            and z["rows"] == z["ec"]
            and not z.get("server_restart")
        )
        b[m] = pl
        moves.append(dict(player=pl, receipt=z))
        if ex.b.winner_after(b, m, pl):
            win = pl
            break
    return dict(
        first=first,
        Y=win,
        moves=moves,
        own=sum(x["receipt"]["rows"] for x in moves if x["player"] == 1),
        opp=sum(x["receipt"]["rows"] for x in moves if x["player"] == -1),
        own_proof=sum(queries(x["receipt"]) for x in moves if x["player"] == 1),
        opp_proof=sum(queries(x["receipt"]) for x in moves if x["player"] == -1),
    )


def source_bank(split):
    f = RUN / ("BEHAV" + ("DEV" if split == "causaldev" else "TEST") + "123.jsonl")
    return {g["opening_id"]: g for g in map(json.loads, f.open()) if g["x_black"]}


def validate_tail(t, board, m, o):
    prev.validate_tail(t, board, m)
    b = board.copy()
    b[m] = 1
    own = opp = 0
    for x in t["moves"]:
        z = x["receipt"]
        pl = x["player"]
        a = "T" if pl == 1 else o
        ex.audit(z, a)
        features(z, b, pl, a)
        if pl == 1:
            own += queries(z)
        else:
            opp += queries(z)
        b[z["best"]] = pl
    assert (own, opp) == (t["own_proof"], t["opp_proof"])


def source_parity(row, g):
    q = row["opening"]
    assert (
        hashlib.sha256(json.dumps(g, sort_keys=True).encode()).hexdigest()
        == q["source_game_sha"]
    )
    i = q["source_index"]
    z = row["arms"]["T"]
    old = g["moves"][i]
    assert (
        z["best"] == old["best"] == q["source_best"]
        and z["rows"] == old["rows"]
        and queries(z) == queries(old)
    )
    t = row["tails"]["X"][str(z["best"])]
    suffix = g["moves"][i + 1 :]
    assert len(t["moves"]) == len(suffix)
    for x, y in zip(t["moves"], suffix):
        r = x["receipt"]
        assert (r["best"], r["rows"], queries(r)) == (y["best"], y["rows"], queries(y))
    assert t["Y"] == 2 * g["x_score"] - 1


def run(split, binary, names):
    import numpy as np, torch

    p = read(D / "PLAN123.json")
    panel = read(D / "REACH123.json")[split]
    assert sha(panel["path"]) == panel["sha256"] and sha(ex.EV) == p["model"]["sha256"]
    os.environ.update(
        QUARTZ_DISABLE_NN_CACHE="1",
        QUARTZ_NO_COMPILE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    ex.prepare()
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(binary)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    sides = {a: ex.b.Side(ex.SPECS[a], "X1") for a in names}
    tails = {o: ex.b.Side(ex.SPECS[o], "X1") for o in OPPONENTS}
    f = RUN / (split.upper() + "123.jsonl")
    assert not f.exists()
    bank = source_bank(split)
    write(
        RUN / (split.upper() + "_MANIFEST123.json"),
        dict(
            plan_sha=sha(D / "PLAN123.json"),
            binary_sha=sha(binary),
            model_sha=sha(ex.EV),
            opening_sha=panel["sha256"],
            names=list(names),
            root_manifests={a: s.manifest_hash for a, s in sides.items()},
            tail_manifests={a: s.manifest_hash for a, s in tails.items()},
        ),
    )
    rng = random.Random(1238 if split == "causaldev" else 1239)
    try:
        with f.open("w") as o:
            for q in read(panel["path"])["openings"]:
                b = np.zeros(49, dtype=np.int8)
                for i, m in enumerate(q["moves"]):
                    b[m] = 1 if i % 2 == 0 else -1
                order = list(names)
                rng.shuffle(order)
                arms = {}
                for a in order:
                    z = sides[a].move(b, 1)
                    ex.audit(z, a)
                    assert not b[z["best"]]
                    features(z, b, 1, a)
                    arms[a] = z
                row = dict(opening=q, arms=arms)
                common(row, names)
                ts = {o: {} for o in OPPONENTS}
                for opp in OPPONENTS:
                    for a in names:
                        m = arms[a]["best"]
                        if str(m) not in ts[opp]:
                            ts[opp][str(m)] = tail(b, m, tails["T"], tails[opp])
                row["tails"] = ts
                source_parity(row, bank[q["family"]])
                o.write(json.dumps(row, separators=(",", ":")) + "\n")
                o.flush()
                print(
                    "ROOT123",
                    split,
                    q["depth"],
                    q["sha"],
                    "tails",
                    sum(map(len, ts.values())),
                    flush=True,
                )
    finally:
        for s in [*sides.values(), *tails.values()]:
            s.close()
    return summarize(split)


def load(s):
    return [json.loads(l) for l in (RUN / (s.upper() + "123.jsonl")).open()]


def verify(rows, split):
    panel = read(D / "REACH123.json")[split]
    assert [r["opening"] for r in rows] == read(panel["path"])["openings"]
    names = FIXED if split == "causaldev" else ex.ARMS
    ct = C.Counter()
    bank = source_bank(split)
    for r in rows:
        b = [0] * 49
        for i, m in enumerate(r["opening"]["moves"]):
            assert not b[m]
            b[m] = 1 if i % 2 == 0 else -1
        assert set(r["arms"]) == set(names)
        for a, z in r["arms"].items():
            ex.audit(z, a)
            features(z, b, 1, a)
            assert not b[z["best"]]
            ps = (ex.decision(z) or {}).get("proofs", [])
            ct.update(
                root_requests=1,
                root_rows=z["rows"],
                proof_queries=queries(z),
                proof_certificates=sum(p["value"] is not None for p in ps),
                proof_branches=len(ps),
            )
        common(r, names)
        source_parity(r, bank[r["opening"]["family"]])
        ct["baseline_suffix_parity"] += 1
        for o in OPPONENTS:
            assert set(r["tails"][o]) == {str(z["best"]) for z in r["arms"].values()}
            for m, t in r["tails"][o].items():
                validate_tail(t, b, int(m), o)
                ct.update(
                    tails=1,
                    tail_moves=len(t["moves"]),
                    tail_rows=t["own"] + t["opp"],
                    tail_queries=t["own_proof"] + t["opp_proof"],
                )
    return dict(ct)


def utility(r, a, o=None, p=PRICE, q=PROOF):
    z = r["arms"][a]
    ops = (o,) if o else OPPONENTS
    return sum(
        F(t["Y"]) - p * (z["rows"] + t["own"]) - q * (queries(z) + t["own_proof"])
        for t in (r["tails"][o][str(z["best"])] for o in ops)
    ) / len(ops)


def summarize(split):
    rows = load(split)
    ct = verify(rows, split)
    names = FIXED if split == "causaldev" else ex.ARMS
    n = len(rows)
    means = {}
    pairs = {}
    for a in names:
        zs = [r["arms"][a] for r in rows]
        means[a] = dict(
            U=float(sum(utility(r, a) for r in rows) / n),
            U_zero_proof_price=float(sum(utility(r, a, q=0) for r in rows) / n),
            U_by_opp={
                o: float(sum(utility(r, a, o) for r in rows) / n) for o in OPPONENTS
            },
            Y={
                o: sum(r["tails"][o][str(r["arms"][a]["best"])]["Y"] for r in rows) / n
                for o in OPPONENTS
            },
            root_rows=sum(z["rows"] for z in zs),
            queries=sum(map(queries, zs)),
            proof_certificates=sum(
                p["value"] is not None
                for z in zs
                for p in (ex.decision(z) or {}).get("proofs", [])
            ),
            root_cpu=sum(z["srv_cpu_ms"] + z["py_cpu_ms"] for z in zs),
            proof_ms=sum(
                p["elapsed_ns"] / 1e6
                for z in zs
                for p in (ex.decision(z) or {}).get("proofs", [])
            ),
        )
    comps = [(a, "T") for a in names if a != "T"] + [
        ("F", "R"),
        ("D", "R"),
        ("U", "V"),
        ("J", "V"),
        ("V", "S"),
        ("R", "S"),
    ]
    if split != "causaldev":
        comps += [(a, b) for a in "BH" for b in "SX"] + [("P", "R"), ("Q", "V")]
    for a, b in comps:
        ds = [utility(r, a) - utility(r, b) for r in rows]
        for r, d in zip(rows, ds):
            x, y = r["arms"][a], r["arms"][b]
            if x["best"] == y["best"]:
                assert d == PRICE * (y["rows"] - x["rows"]) + PROOF * (
                    queries(y) - queries(x)
                )
        rng = random.Random(12388)
        boot = sorted(float(sum(rng.choice(ds) for _ in ds) / n) for _ in range(2000))
        pairs[a + "__" + b] = dict(
            mean=float(sum(ds) / n),
            ci=[boot[50], boot[1950]],
            same=sum(r["arms"][a]["best"] == r["arms"][b]["best"] for r in rows),
            positive=sum(x > 0 for x in ds),
            negative=sum(x < 0 for x in ds),
            by_opp={
                o: float(sum(utility(r, a, o) - utility(r, b, o) for r in rows) / n)
                for o in OPPONENTS
            },
        )
    oracle = sum(max(utility(r, a) for a in FIXED) for r in rows) / n
    best = max(FIXED, key=lambda a: means[a]["U"])
    out = dict(
        counts=ct,
        means=means,
        pairs=pairs,
        best_fixed=best,
        oracle=float(oracle),
        headroom=float(oracle) - means[best]["U"],
        source_sha=sha(RUN / (split.upper() + "123.jsonl")),
        scope="one actual reached root per opening family; paired T-continuation advantages, two fixed opponents averaged; proof and NN future costs included",
    )
    write(D / ("SUMMARY_" + split.upper() + "123.json"), out)
    return out
