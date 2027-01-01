"""Actual fixed-tail paired root interventions, ridge fit and native replay."""

from checkpoint116 import *
import experiment116 as ex
import random, collections as C
from fractions import Fraction as F

PRICE = F(1, 128)
ARMS = ex.ARMS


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
        assert z["rows"] <= 16 and z["it"] <= 64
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


def kg2(a, m):
    if a["exact"] is not None:
        return 0.0
    n, w = a["n"], a["w"]
    q = w / (n + 2)
    alpha = (n + 2 + w) / 2
    beta = (n + 2 - w) / 2
    return max(
        0.0,
        (
            alpha * (alpha + 1) * max(m, (w + 2) / (n + 4))
            + 2 * alpha * beta * max(m, w / (n + 4))
            + beta * (beta + 1) * max(m, (w - 2) / (n + 4))
        )
        / ((n + 2) * (n + 3))
        - max(m, q),
    )


def features(z, depth):
    r = ex.receipt(z)
    if not r or r.get("decision116") is None:
        return None
    d = r["decision116"]
    arms = d["arms"]
    assert sum(a["n"] for a in arms) == 16
    assert sum(a["paid"] for a in arms) + r["initial_paid"] == d["paid"]
    counts = C.Counter()
    sums = C.Counter()
    paid = C.Counter()
    for t in r["steps"][:16]:
        counts[t["arm"]] += 1
        sums[t["arm"]] += t["reward"]
        paid[t["arm"]] += t["nn"]
    for i, a in enumerate(arms):
        assert (
            a["n"] == counts[i]
            and abs(a["w"] - sums[i]) < 1e-8
            and a["paid"] == paid[i]
        )
    qs = [
        a["exact"]
        if a["exact"] is not None
        else max(-1.0, min(1.0, a["w"] / (a["n"] + 2)))
        for a in arms
    ]
    viable = [i for i, a in enumerate(arms) if a["exact"] != -1]
    ns = sorted((arms[i]["n"] for i in viable), reverse=True) + [0, 0]
    v = sorted((qs[i] for i in viable), reverse=True)
    gap = v[0] - v[1] if len(v) >= 2 else 0
    best_score = 1e-12
    focus = None
    maxkg = 0.0
    for i, a in enumerate(arms[: d["visible"]]):
        if a["exact"] is not None:
            continue
        g = kg2(a, max([q for j, q in enumerate(qs) if i != j] or [-1.0]))
        maxkg = max(maxkg, g)
        s = g / (0.125 + (a["paid"] + 1) / (a["n"] + 2))
        if s > best_score:
            best_score = s
            focus = i
    x = [
        1.0,
        depth / 49,
        d["paid"] / 17,
        (ns[0] - ns[1]) / 16,
        sum(a["exact"] is not None for a in arms) / len(arms),
        gap / 2,
        maxkg,
    ]
    assert d["legal"] == 49 - depth
    assert all(abs(a - b) < 1e-10 for a, b in zip(x, d["features"])), (x, d["features"])
    # Floating-point tie may select a different indistinguishable arm. Only
    # allow such differences when their independent score agrees numerically.
    if focus != d["focus"]:
        assert focus is not None and d["focus"] is not None
        a = arms[d["focus"]]
        g = kg2(a, max(q for j, q in enumerate(qs) if j != d["focus"]))
        assert abs(g / (0.125 + (a["paid"] + 1) / (a["n"] + 2)) - best_score) < 1e-10
    return x


def same_policy(z, y):
    for k in ("best", "it", "ec", "rows", "v"):
        assert z[k] == y[k], (k, z[k], y[k])
    a, b = ex.receipt(z), ex.receipt(y)
    if a and b:
        assert a["steps"] == b["steps"]
    else:
        assert a is None and b is None


def run(split):
    import numpy as np, torch

    p = read(D / "PLAN116.json")
    panel = p["panels"][split]
    assert sha(panel["path"]) == panel["sha256"]
    assert sha(ex.EV) == p["model"]["sha256"]
    binary = ex.PREFIT if split == "causaldev" else ex.NEW
    names = ARMS if split == "causaldev" else (*ARMS, "A")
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
    ts = ex.b.Side(ex.SPECS["TAIL"], "X1")
    out = RUN / (split.upper() + "116.jsonl")
    assert not out.exists()
    write(
        RUN / (split.upper() + "_MANIFEST116.json"),
        dict(
            plan_sha=sha(D / "PLAN116.json"),
            binary_sha=sha(binary),
            model_sha=sha(ex.EV),
            script_sha=sha(Path(__file__)),
            opening_sha=panel["sha256"],
            specs=ex.SPECS,
            root_manifests={a: s.manifest_hash for a, s in sides.items()},
            tail_manifest=ts.manifest_hash,
        ),
    )
    rng = random.Random(1168 if split == "causaldev" else 1169)
    try:
        with out.open("w") as o:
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
                    assert b[z["best"]] == 0
                    features(z, q["depth"])
                    arms[a] = z
                for a, c in (("P", "C"), ("P", "F"), ("C", "R"), ("R", "U")):
                    ex.prefix(ex.receipt(arms[a]), ex.receipt(arms[c]))
                assert arms["R"]["rows"] == arms["U"]["rows"]
                if "A" in arms:
                    z = ex.receipt(arms["A"])
                    d = (z or {}).get("decision116")
                    choose = "PCF"[d["action"]] if d is not None else "P"
                    same_policy(arms["A"], arms[choose])
                tails = {}
                for a in names:
                    m = arms[a]["best"]
                    if str(m) not in tails:
                        tails[str(m)] = tail(b, m, ts)
                o.write(
                    json.dumps(
                        dict(opening=q, arms=arms, tails=tails), separators=(",", ":")
                    )
                    + "\n"
                )
                o.flush()
                print(
                    "ROOT116",
                    split,
                    q["depth"],
                    q["sha"],
                    "tails",
                    len(tails),
                    flush=True,
                )
    finally:
        for s in [*sides.values(), ts]:
            s.close()
    return summarize(split)


def load(split):
    return [json.loads(l) for l in (RUN / (split.upper() + "116.jsonl")).open()]


def verify(rows, split):
    p = read(D / "PLAN116.json")
    assert [r["opening"] for r in rows] == read(p["panels"][split]["path"])["openings"]
    names = ARMS if split == "causaldev" else (*ARMS, "A")
    ct = C.Counter()
    for r in rows:
        q = r["opening"]
        b = [0] * 49
        pl = 1
        for m in q["moves"]:
            assert b[m] == 0
            b[m] = pl
            pl = -pl
        assert pl == 1 and set(r["arms"]) == set(names)
        for a, z in r["arms"].items():
            ex.audit(z, a)
            features(z, q["depth"])
            assert b[z["best"]] == 0
            ct.update(
                root_requests=1,
                root_rows=z["rows"],
                focus_visits=sum(
                    t["forced"] for t in (ex.receipt(z) or {}).get("steps", [])
                ),
            )
        for a, c in (("P", "C"), ("P", "F"), ("C", "R"), ("R", "U")):
            ex.prefix(ex.receipt(r["arms"][a]), ex.receipt(r["arms"][c]))
        if "A" in names:
            d = (ex.receipt(r["arms"]["A"]) or {}).get("decision116")
            choose = "PCF"[d["action"]] if d else "P"
            same_policy(r["arms"]["A"], r["arms"][choose])
            ct["native_" + choose] += 1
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
                z = x["receipt"]
                mv = z["best"]
                assert (
                    not win
                    and x["player"] == pl
                    and bb[mv] == 0
                    and z["rows"] == z["ec"]
                    and not z.get("server_restart")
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


def utility(r, a, price=PRICE):
    z = r["arms"][a]
    t = r["tails"][str(z["best"])]
    return F(t["Y"]) - price * (z["rows"] + t["own"])


def summarize(split):
    rows = load(split)
    ct = verify(rows, split)
    names = ARMS if split == "causaldev" else (*ARMS, "A")
    means = {}
    pairs = {}
    n = len(rows)
    for a in names:
        zs = [r["arms"][a] for r in rows]
        ts = [r["tails"][str(z["best"])] for r, z in zip(rows, zs)]
        means[a] = dict(
            U=float(sum(utility(r, a) for r in rows) / n),
            Y=sum(t["Y"] for t in ts) / n,
            root_rows=sum(z["rows"] for z in zs),
            own_tail=sum(t["own"] for t in ts),
            root_visits=sum(z["it"] for z in zs),
        )
    for a, b in (
        ("C", "P"),
        ("F", "P"),
        ("F", "C"),
        ("R", "U"),
        ("C", "R"),
        *((("A", "P"), ("A", "C"), ("A", "F")) if split == "causaltest" else ()),
    ):
        ds = [utility(r, a) - utility(r, b) for r in rows]
        for r, d in zip(rows, ds):
            x, y = r["arms"][a], r["arms"][b]
            u, v = r["tails"][str(x["best"])], r["tails"][str(y["best"])]
            assert d == F(y["rows"] - x["rows"], 128) + int(x["best"] != y["best"]) * (
                F(u["Y"] - v["Y"]) - F(u["own"] - v["own"], 128)
            )
        rng = random.Random(11688)
        boot = []
        strata = {
            d: [x for x, r in zip(ds, rows) if r["opening"]["depth"] == d]
            for d in (4, 6, 8, 10, 12, 14)
        }
        for _ in range(2000):
            boot.append(
                float(sum(rng.choice(v) for v in strata.values() for _ in v) / n)
            )
        boot.sort()
        pairs[a + "__" + b] = dict(
            mean=float(sum(ds) / n),
            ci=[boot[50], boot[1950]],
            positive=sum(x > 0 for x in ds),
            negative=sum(x < 0 for x in ds),
            same=sum(r["arms"][a]["best"] == r["arms"][b]["best"] for r in rows),
            headroom=float(
                min(sum(max(F(0), x) for x in ds), sum(max(F(0), -x) for x in ds)) / n
            ),
            sensitivity={
                str(p): float(
                    sum(utility(r, a, p) - utility(r, b, p) for r in rows) / n
                )
                for p in (F(0), F(1, 256), PRICE, F(1, 64))
            },
        )
    oracle = float(sum(max(utility(r, a) for a in "PCF") for r in rows) / n)
    best = max("PCF", key=lambda a: means[a]["U"])
    out = dict(
        counts=ct,
        means=means,
        pairs=pairs,
        best_fixed=best,
        oracle=oracle,
        headroom=oracle - means[best]["U"],
        source_sha=sha(RUN / (split.upper() + "116.jsonl")),
        scope="fixed-tail terminal utility, stratified sample descriptive bootstrap, no NI or true minimax utility claim",
    )
    write(D / ("SUMMARY_" + split.upper() + "116.json"), out)
    return out


def fit():
    import numpy as np

    rows = load("causaldev")
    X = []
    Y = []
    for r in rows:
        x = features(r["arms"]["P"], r["opening"]["depth"])
        if x is None:
            continue
        X.append(x)
        Y.append([float(utility(r, a) - utility(r, "P")) for a in ("C", "F")])
    X = np.array(X)
    Y = np.array(Y)
    assert len(X) > 0
    cols = {"constant": [0], "resource": [0, 1, 2, 3], "joint": list(range(7))}
    models = {}
    for k, idx in cols.items():
        a = X[:, idx]
        w = np.linalg.solve(a.T @ a + np.diag([0.25] + [2.0] * (len(idx) - 1)), a.T @ Y)
        full = np.zeros((2, 7))
        full[:, idx] = w.T
        models[k] = full.tolist()
    out = dict(
        n=len(X),
        total=len(rows),
        models=models,
        columns=cols,
        source_sha=sha(RUN / "CAUSALDEV116.jsonl"),
        plan_sha=sha(D / "PLAN116.json"),
        scope="development paired utility ridge, no outcome-derived model selection; joint frozen native",
    )
    write(D / "GATELOCK116.json", out)
    path = ROOT / "src/mcts/adaptive116_weights.rs"
    path.write_text(
        "// Frozen development-only ridge. Source SHA-256: "
        + out["source_sha"]
        + "\nconst WEIGHTS: [[f64;7];2] = [\n"
        + ",\n".join(
            "    [" + ", ".join(format(v, ".17e") for v in a) + "]"
            for a in models["joint"]
        )
        + "\n];\n"
    )
    return out


def test():
    import numpy as np

    rows = load("causaltest")
    g = read(D / "GATELOCK116.json")
    assert g["source_sha"] == sha(RUN / "CAUSALDEV116.jsonl")
    result = {}
    for k, w in g["models"].items():
        w = np.array(w)
        loss = []
        us = []
        c = C.Counter()
        for r in rows:
            x = features(r["arms"]["P"], r["opening"]["depth"])
            if x is None:
                a = "P"
            else:
                pred = w @ np.array(x)
                a = "PCF"[int(np.argmax([0, *pred]))]
                y = np.array(
                    [float(utility(r, z) - utility(r, "P")) for z in ("C", "F")]
                )
                loss.extend((pred - y) ** 2)
                if k == "joint":
                    d = (ex.receipt(r["arms"]["A"]) or {}).get("decision116")
                    assert d is not None
                    assert (
                        np.max(np.abs(pred - np.array(d["values"]))) < 1e-10
                        and "PCF"[d["action"]] == a
                    )
            c[a] += 1
            us.append(utility(r, a))
            if k == "joint":
                assert utility(r, "A") == utility(r, a)
        result[k] = dict(
            U=float(sum(us) / len(us)),
            mse=float(np.mean(loss)) if loss else None,
            choices=dict(c),
        )
    result["scope"] = (
        "joint actual native replay parity; constant/resource variants offline on real paired actions, chosen observation dependent, small stratified sample"
    )
    write(D / "PREDICTION116.json", result)
    return result
