"""Actual paired intervention root queries and fixed continuation trajectories."""

from checkpoint115 import *
import experiment115 as ex
import collections as C, random, statistics as st
from fractions import Fraction as F

ARMS = ("PREFIX", "F0", "F1", "N0", "N1", "PF", "PN")
PAIRS = (
    ("F1", "F0"),
    ("N1", "N0"),
    ("N0", "F0"),
    ("N1", "F1"),
    ("PF", "F1"),
    ("PN", "N1"),
    ("F1", "PREFIX"),
    ("N1", "PREFIX"),
    ("PN", "PREFIX"),
)
PRICE = F(1, 128)


def tail(board, first, side):
    b = board.copy()
    assert b[first] == 0
    b[first] = 1
    moves = []
    winner = 1 if ex.b.winner_after(b, first, 1) else 0
    pl = -1
    while not winner and any(v == 0 for v in b):
        z = side.move(b, pl)
        m = z["best"]
        assert (
            0 <= m < 49
            and b[m] == 0
            and z["ec"] == z["rows"]
            and not z.get("server_restart")
        )
        b[m] = pl
        moves.append(dict(player=pl, receipt=z))
        if ex.b.winner_after(b, m, pl):
            winner = pl
            break
        pl = -pl
    return dict(
        first=first,
        moves=moves,
        Y=winner,
        own=sum(x["receipt"]["rows"] for x in moves if x["player"] == 1),
        opp=sum(x["receipt"]["rows"] for x in moves if x["player"] == -1),
    )


def run(split):
    import numpy as np, torch

    ex.check("RUNFREEZE115.json")
    p = read(D / "PLAN115.json")
    assert p["price"] == float(PRICE)
    assert sha(ex.EV) == p["models"]["X1"]["sha256"]
    assert sha(p["panels"][split]["path"]) == p["panels"][split]["sha256"]
    os.environ.update(
        QUARTZ_DISABLE_NN_CACHE="1",
        QUARTZ_NO_COMPILE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    ex.prepare()
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(ex.NEW)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    sides = {a: ex.b.Side(ex.SPECS[a], "X1") for a in ARMS}
    ts = ex.b.Side(ex.SPECS["TAIL"], "X1")
    out = RUN / (split.upper() + "115.jsonl")
    assert not out.exists()
    rng = random.Random(1158 if split == "causaldev" else 1159)
    write(
        RUN / (split.upper() + "_MANIFEST115.json"),
        dict(
            split=split,
            plan_sha=sha(D / "PLAN115.json"),
            model_sha=sha(ex.EV),
            binary_sha=sha(ex.NEW),
            script_sha=sha(Path(__file__)),
            arms=ex.SPECS,
            opening_sha=p["panels"][split]["sha256"],
            tail_manifest=ts.manifest_hash,
            root_manifests={a: v.manifest_hash for a, v in sides.items()},
        ),
    )
    try:
        with out.open("w") as o:
            for q in read(p["panels"][split]["path"])["openings"]:
                b = np.zeros(49, dtype=np.int8)
                for i, m in enumerate(q["moves"]):
                    b[m] = 1 if i % 2 == 0 else -1
                names = list(ARMS)
                rng.shuffle(names)
                arms = {}
                for a in names:
                    z = sides[a].move(b, 1)
                    assert not z.get("server_restart") and b[z["best"]] == 0
                    ex.audit_receipt(z, a)
                    arms[a] = z
                pref = {}
                for a, c in (
                    ("F0", "F1"),
                    ("N0", "N1"),
                    ("PREFIX", "F1"),
                    ("F1", "N1"),
                ):
                    u = (arms[a].get("meta") or {}).get("reinvest114")
                    v = (arms[c].get("meta") or {}).get("reinvest114")
                    if u and v:
                        ex.assert_prefix(u, v)
                        pref[a + "__" + c] = min(u["visits"], v["visits"])
                    else:
                        assert (
                            arms[a]["best"] == arms[c]["best"]
                            and arms[a]["ec"] == arms[c]["ec"] == 0
                        )
                        pref[a + "__" + c] = 0
                tails = {}
                for a in ARMS:
                    m = arms[a]["best"]
                    if str(m) not in tails:
                        tails[str(m)] = tail(b, m, ts)
                rec = dict(opening=q, arms=arms, tails=tails, prefix_equal_steps=pref)
                o.write(json.dumps(rec, separators=(",", ":")) + "\n")
                o.flush()
                print(
                    "CAUSAL115",
                    split,
                    q["opening_id"],
                    "unique_tails",
                    len(tails),
                    flush=True,
                )
    finally:
        for s in [*sides.values(), ts]:
            s.close()
    return summarize(split)


def load(split):
    f = RUN / (split.upper() + "115.jsonl")
    return [json.loads(l) for l in f.open()]


def verify(rows, split):
    p = read(D / "PLAN115.json")
    expected = read(p["panels"][split]["path"])["openings"]
    assert [r["opening"] for r in rows] == expected
    ct = C.Counter()
    for r in rows:
        b = [0] * 49
        pl = 1
        for m in r["opening"]["moves"]:
            assert b[m] == 0
            b[m] = pl
            pl = -pl
        assert pl == 1 and set(r["arms"]) == set(ARMS)
        for a, z in r["arms"].items():
            ex.audit_receipt(z, a)
            assert b[z["best"]] == 0 and not z.get("server_restart")
            ct.update(root_requests=1, root_rows=z["rows"])
        assert set(r["tails"]) == {str(z["best"]) for z in r["arms"].values()}
        for m, t in r["tails"].items():
            m = int(m)
            bb = b.copy()
            bb[m] = 1
            assert m == t["first"]
            pl = -1
            win = 1 if ex.b.winner_after(bb, m, 1) else 0
            own = opp = 0
            for i, x in enumerate(t["moves"]):
                assert not win and x["player"] == pl
                z = x["receipt"]
                mv = z["best"]
                assert (
                    bb[mv] == 0 and z["rows"] == z["ec"] and not z.get("server_restart")
                )
                assert z["rows"] <= 16 and z["it"] <= 64
                if pl == 1:
                    own += z["rows"]
                else:
                    opp += z["rows"]
                bb[mv] = pl
                if ex.b.winner_after(bb, mv, pl):
                    win = pl
                    assert i == len(t["moves"]) - 1
                pl = -pl
            assert win or all(bb)
            assert (win, own, opp) == (t["Y"], t["own"], t["opp"])
            ct.update(tails=1, tail_moves=len(t["moves"]), tail_rows=own + opp)
    return dict(ct)


def cost(r, a):
    z = r["arms"][a]
    t = r["tails"][str(z["best"])]
    return (t["Y"], z["rows"], t["own"], t["opp"], z["best"])


def utility(r, a, price=PRICE):
    y, k, c, o, m = cost(r, a)
    return F(y) - price * (k + c)


def summarize(split):
    rows = load(split)
    counts = verify(rows, split)
    means = {}
    for a in ARMS:
        cs = [cost(r, a) for r in rows]
        means[a] = dict(
            mean_payoff=sum(x[0] for x in cs) / len(cs),
            root_rows=sum(x[1] for x in cs),
            tail_own=sum(x[2] for x in cs),
            tail_opp=sum(x[3] for x in cs),
            mean_u=float(sum(utility(r, a) for r in rows) / len(rows)),
            root_visits=sum(r["arms"][a]["it"] for r in rows),
        )
    pairs = {}
    for a, b in PAIRS:
        ds = []
        same = 0
        pos = neg = 0
        dy = dk = dt = do = 0
        for r in rows:
            x, y = cost(r, a), cost(r, b)
            j = int(x[4] != y[4])
            same += 1 - j
            d = utility(r, a) - utility(r, b)
            rhs = -PRICE * (x[1] - y[1]) + j * (F(x[0] - y[0]) - PRICE * (x[2] - y[2]))
            assert d == rhs
            if not j:
                assert x[0] == y[0] and x[2:4] == y[2:4]
            ds.append(d)
            pos += d > 0
            neg += d < 0
            dy += x[0] - y[0]
            dk += x[1] - y[1]
            dt += x[2] - y[2]
            do += x[3] - y[3]
        p = sum(max(F(0), d) for d in ds) / len(ds)
        n = sum(max(F(0), -d) for d in ds) / len(ds)
        pairs[a + "__" + b] = dict(
            n=len(rows),
            same_action=same,
            delta_payoff=dy,
            delta_root_rows=dk,
            delta_tail_own=dt,
            delta_tail_opp=do,
            mean_delta_u=float(sum(ds) / len(ds)),
            positive=pos,
            negative=neg,
            oracle_headroom_vs_best_fixed=float(min(p, n)),
            sensitivity={
                str(q): float(
                    sum(utility(r, a, q) - utility(r, b, q) for r in rows) / len(rows)
                )
                for q in (F(0), F(1, 256), PRICE, F(1, 64))
            },
        )
    inter = [
        utility(r, "N1") - utility(r, "N0") - utility(r, "F1") + utility(r, "F0")
        for r in rows
    ]
    best = max(means, key=lambda a: means[a]["mean_u"])
    oracle = sum(max(utility(r, a) for a in ARMS) for r in rows) / len(rows)
    out = dict(
        counts=counts,
        means=means,
        pairs=pairs,
        interaction_mean=float(sum(inter) / len(rows)),
        best_fixed=best,
        oracle_mean=float(oracle),
        oracle_headroom=float(oracle) - means[best]["mean_u"],
        source_sha=sha(RUN / (split.upper() + "115.jsonl")),
        scope="actual terminal common-tail counterfactuals for fixed policies, one tail per unique action within root, not minimax or independent arms",
    )
    write(D / ("SUMMARY_" + split.upper() + "115.json"), out)
    return out


def feature(r):
    z = r["arms"]["PREFIX"]
    q = (z.get("meta") or {}).get("reinvest114")
    if not q or q["reason"] in ("exact_win", "all_exact", "no_edges"):
        return "solved"
    ns = C.Counter(t["arm"] for t in q["steps"])
    nn = sorted(ns.values(), reverse=True) + [0, 0]
    return ("near" if nn[0] - nn[1] <= 4 else "far") + (
        "_high" if z["rows"] >= 8 else "_low"
    )


def fit_gate():
    # Fixed feature function before any causal observations. Shrink conditional
    # utility difference toward global mean by 4 pseudo-observations.
    rows = load("causaldev")
    ds = [utility(r, "F1") - utility(r, "PREFIX") for r in rows]
    g = sum(ds) / len(ds)
    buckets = C.defaultdict(list)
    for r, d in zip(rows, ds):
        buckets[feature(r)].append(d)
    means = {k: float((sum(v) + 4 * g) / (len(v) + 4)) for k, v in buckets.items()}
    out = dict(
        feature="prefix visit gap<=4, root rows>=8; solved STOP",
        shrink=4,
        global_mean=float(g),
        means=means,
        counts={k: len(v) for k, v in buckets.items()},
        source_sha=sha(RUN / "CAUSALDEV115.jsonl"),
        rule="continue iff conditional mean DeltaU>0 and unresolved; otherwise STOP",
        scope="frozen before causaltest; offline only, actual paired continuation labels",
    )
    write(D / "GATELOCK115.json", out)
    return out


def test_gate():
    g = read(D / "GATELOCK115.json")
    assert g["source_sha"] == sha(RUN / "CAUSALDEV115.jsonl")
    rows = load("causaltest")
    act = []
    for r in rows:
        k = feature(r)
        a = (
            "F1"
            if k != "solved" and g["means"].get(k, g["global_mean"]) > 0
            else "PREFIX"
        )
        act.append(a)
    u = sum(utility(r, a) for r, a in zip(rows, act)) / len(rows)
    stop = sum(utility(r, "PREFIX") for r in rows) / len(rows)
    cont = sum(utility(r, "F1") for r in rows) / len(rows)
    out = dict(
        n=len(rows),
        continue_count=act.count("F1"),
        mean_u=float(u),
        stop=float(stop),
        continue_fixed=float(cont),
        gain_vs_best_fixed=float(u - max(stop, cont)),
        source_sha=sha(RUN / "CAUSALTEST115.jsonl"),
        gate_sha=sha(D / "GATELOCK115.json"),
        scope="held-out offline policy replay using actual root queries and terminal tails, not newly deployed native gate",
    )
    write(D / "GATE_TEST115.json", out)
    return out
