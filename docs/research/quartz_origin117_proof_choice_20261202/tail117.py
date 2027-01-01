"""Actual native prefix interventions, distinct common tails and masked utility fit."""

from checkpoint117 import *
import experiment117 as ex
from math117 import probe
from fractions import Fraction as F
import collections as C, random

PRICE = F(1, 128)
PROOF_PRICE = F(1, 4096)
ARMS = ex.ARMS
OPPONENTS = ("TAIL", "OPP")


def queries(z):
    return sum(p["work"]["queries"] for p in (ex.decision(z) or {}).get("proofs", []))


def features(z, board, pl, check_proof=True):
    d = ex.decision(z)
    if not d:
        return None
    b = d["base"]
    arms = b["arms"]
    r = ex.receipt(z)
    assert (
        b["legal"] == sum(x == 0 for x in board)
        and b["paid"] == sum(t["nn"] for t in r["steps"][:16]) + r["initial_paid"]
    )
    ns = C.Counter()
    ws = C.Counter()
    cs = C.Counter()
    moves = {}
    for t in r["steps"][:16]:
        i = t["arm"]
        ns[i] += 1
        ws[i] += t["reward"]
        cs[i] += t["nn"]
        moves[i] = t["move_idx"]
    for i, a in enumerate(arms):
        assert a["n"] == ns[i] and abs(a["w"] - ws[i]) < 1e-8 and a["paid"] == cs[i]
    qs = [a["exact"] if a["exact"] is not None else a["w"] / (a["n"] + 2) for a in arms]
    viable = [i for i, a in enumerate(arms) if a["exact"] != -1]
    visits = sorted((arms[i]["n"] for i in viable), reverse=True) + [0, 0]
    v = sorted((qs[i] for i in viable), reverse=True)
    scores = {}
    maxg = 0.0
    for i, a in enumerate(arms[: b["visible"]]):
        if a["exact"] is not None:
            continue
        n, w = a["n"], a["w"]
        m = max([q for j, q in enumerate(qs) if j != i] or [-1.0])
        al, be = (n + 2 + w) / 2, (n + 2 - w) / 2
        g = max(
            0.0,
            (
                al * (al + 1) * max(m, (w + 2) / (n + 4))
                + 2 * al * be * max(m, w / (n + 4))
                + be * (be + 1) * max(m, (w - 2) / (n + 4))
            )
            / ((n + 2) * (n + 3))
            - max(m, qs[i]),
        )
        maxg = max(maxg, g)
        scores[i] = g / (0.125 + (a["paid"] + 1) / (n + 2))
    focus = b["focus"]
    if focus is None:
        assert max(scores.values(), default=0) <= 1.0001e-12
    else:
        assert (
            focus in scores
            and abs(scores[focus] - max(scores.values())) < 1e-10
            and scores[focus] > 0.0
        )
    candidates = sorted(
        (i for i, a in enumerate(arms[: b["visible"]]) if a["exact"] is None),
        key=lambda i: (arms[i]["n"], i),
        reverse=True,
    )[:2]
    assert candidates == d["candidates"]
    avail = [True, True, focus is not None, bool(candidates)]
    assert avail == d["available"]
    x = [
        1.0,
        (49 - b["legal"]) / 49,
        b["paid"] / 17,
        (visits[0] - visits[1]) / 16,
        sum(a["exact"] is not None for a in arms) / len(arms),
        (v[0] - v[1]) / 2 if len(v) >= 2 else 0.0,
        maxg,
        int(avail[2]),
        int(avail[3]),
    ]
    assert all(abs(u - v) < 1e-10 for u, v in zip(x, d["features"]))
    if d["action"] == 3:
        assert (
            d["proofs"]
            and [p["index"] for p in d["proofs"]] == candidates[: len(d["proofs"])]
        )
        a = sum(1 << i for i, x in enumerate(board) if x == pl)
        bb = sum(1 << i for i, x in enumerate(board) if x == -pl)
        exact = [v["exact"] for v in arms]
        for p in d["proofs"]:
            m, i = p["move_idx"], p["index"]
            assert (
                board[m] == 0 and (i not in moves or moves[i] == m) and exact[i] is None
            )
            if check_proof:
                vv, c = probe(bb, a | (1 << m), depth=2, cap=64)
                assert p["value"] == (None if vv is None else -vv), (p, vv)
                assert p["work"]["queries"] == c, (p, c)
            if p["value"] is not None:
                exact[i] = p["value"]
        wins = [i for i, e in enumerate(exact) if e == 1]
        if wins:
            idx = wins[0]
        elif all(e is not None for e in exact):
            idx = max(range(len(exact)), key=lambda i: (exact[i], arms[i]["n"], i))
        else:
            good = [i for i, e in enumerate(exact) if e != -1] or list(
                range(len(exact))
            )
            idx = max(good, key=lambda i: (arms[i]["n"], i))
        assert idx == r["recommended_idx"]
        if idx in moves:
            assert z["best"] == moves[idx]
    return x


def same(z, y):
    for k in ("best", "it", "ec", "rows", "v"):
        assert z[k] == y[k], (k, z[k], y[k])
    r, s = ex.receipt(z), ex.receipt(y)
    if r and s:
        assert r["steps"] == s["steps"]

        def p(d):
            return [
                {k: v for k, v in x.items() if k != "elapsed_ns"}
                for x in (d or {}).get("proofs", [])
            ]

        assert p(ex.decision(z)) == p(ex.decision(y))
    else:
        assert not r and not s


def tail(board, first, own, opp):
    b = board.copy()
    assert b[first] == 0
    b[first] = 1
    moves = []
    win = 1 if ex.b.winner_after(b, first, 1) else 0
    while not win and any(v == 0 for v in b):
        pl = 1 if len(moves) % 2 == 1 else -1
        assert sum(v == 1 for v in b) == sum(v == -1 for v in b) + (
            1 if pl == -1 else 0
        )
        z = (own if pl == 1 else opp).move(b, pl)
        m = z["best"]
        assert (
            0 <= m < 49
            and b[m] == 0
            and z["rows"] == z["ec"]
            and not z.get("server_restart")
            and z["rows"] <= 16
            and z["it"] <= 64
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
    )


def run(split):
    import numpy as np, torch

    p = read(D / "PLAN117.json")
    panel = p["panels"][split]
    assert sha(panel["path"]) == panel["sha256"] and sha(ex.EV) == p["model"]["sha256"]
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
    tails = {o: ex.b.Side(ex.SPECS[o], "X1") for o in OPPONENTS}
    f = RUN / (split.upper() + "117.jsonl")
    assert not f.exists()
    write(
        RUN / (split.upper() + "_MANIFEST117.json"),
        dict(
            plan_sha=sha(D / "PLAN117.json"),
            binary_sha=sha(binary),
            model_sha=sha(ex.EV),
            script_sha=sha(Path(__file__)),
            opening_sha=panel["sha256"],
            specs=ex.SPECS,
            root_manifests={a: s.manifest_hash for a, s in sides.items()},
            tail_manifests={a: s.manifest_hash for a, s in tails.items()},
        ),
    )
    rng = random.Random(1178 if split == "causaldev" else 1179)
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
                    assert b[z["best"]] == 0
                    features(z, b, 1)
                    arms[a] = z
                for z in arms.values():
                    ex.prefix(arms["P"], z)
                assert arms["B"]["rows"] == arms["P"]["rows"]
                d = ex.decision(arms["F"])
                if d and not d["available"][2]:
                    same(arms["F"], arms["C"])
                if "A" in arms:
                    d = ex.decision(arms["A"])
                    same(arms["A"], arms["PCFB"[d["action"]] if d else "P"])
                ts = {o: {} for o in OPPONENTS}
                for opp in OPPONENTS:
                    for a in names:
                        m = arms[a]["best"]
                        if str(m) not in ts[opp]:
                            ts[opp][str(m)] = tail(b, m, tails["TAIL"], tails[opp])
                o.write(
                    json.dumps(
                        dict(opening=q, arms=arms, tails=ts), separators=(",", ":")
                    )
                    + "\n"
                )
                o.flush()
                print(
                    "ROOT117",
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
    return [json.loads(l) for l in (RUN / (s.upper() + "117.jsonl")).open()]


def verify(rows, split):
    panel = read(D / "PLAN117.json")["panels"][split]
    assert [r["opening"] for r in rows] == read(panel["path"])["openings"]
    names = ARMS if split == "causaldev" else (*ARMS, "A")
    ct = C.Counter()
    for r in rows:
        b = [0] * 49
        for i, m in enumerate(r["opening"]["moves"]):
            assert b[m] == 0
            b[m] = 1 if i % 2 == 0 else -1
        assert set(r["arms"]) == set(names)
        for a, z in r["arms"].items():
            ex.audit(z, a)
            features(z, b, 1)
            assert b[z["best"]] == 0
            d = ex.decision(z)
            ps = (d or {}).get("proofs", [])
            ct.update(
                root_requests=1,
                root_rows=z["rows"],
                proof_queries=queries(z),
                proof_branches=len(ps),
                proof_certificates=sum(p["value"] is not None for p in ps),
                proof_wins=sum(p["value"] == 1 for p in ps),
                proof_losses=sum(p["value"] == -1 for p in ps),
            )
            ct["forced_visits"] += sum(
                t["forced"] for t in (ex.receipt(z) or {}).get("steps", [])
            )
            ex.prefix(r["arms"]["P"], z)
        assert r["arms"]["B"]["rows"] == r["arms"]["P"]["rows"]
        d = ex.decision(r["arms"]["F"])
        if d and not d["available"][2]:
            same(r["arms"]["F"], r["arms"]["C"])
            ct["fixed_F_alias"] += 1
        if "A" in names:
            d = ex.decision(r["arms"]["A"])
            a = "PCFB"[d["action"]] if d else "P"
            same(r["arms"]["A"], r["arms"][a])
            ct["A_" + a] += 1
        for o in OPPONENTS:
            assert set(r["tails"][o]) == {str(z["best"]) for z in r["arms"].values()}
            for m, t in r["tails"][o].items():
                m = int(m)
                bb = b.copy()
                bb[m] = 1
                assert m == t["first"]
                pl = -1
                win = 1 if ex.b.winner_after(bb, m, 1) else 0
                own = opp = 0
                for i, x in enumerate(t["moves"]):
                    pl = 1 if i % 2 == 1 else -1
                    assert sum(v == 1 for v in bb) == sum(v == -1 for v in bb) + (
                        1 if pl == -1 else 0
                    )
                    z = x["receipt"]
                    mv = z["best"]
                    assert (
                        not win
                        and x["player"] == pl
                        and bb[mv] == 0
                        and z["rows"] == z["ec"]
                        and not z.get("server_restart")
                        and z["rows"] <= 16
                        and z["it"] <= 64
                    )
                    if pl == 1:
                        own += z["rows"]
                    else:
                        opp += z["rows"]
                    bb[mv] = pl
                    if ex.b.winner_after(bb, mv, pl):
                        win = pl
                        assert i == len(t["moves"]) - 1
                assert win or all(bb)
                assert (win, own, opp) == (t["Y"], t["own"], t["opp"])
                ct.update(tails=1, tail_moves=len(t["moves"]), tail_rows=own + opp)
    return dict(ct)


def utility(r, a, o=None, p=PRICE, q=PROOF_PRICE):
    z = r["arms"][a]
    ops = (o,) if o else OPPONENTS
    return sum(
        F(r["tails"][o][str(z["best"])]["Y"])
        - p * (z["rows"] + r["tails"][o][str(z["best"])]["own"])
        for o in ops
    ) / len(ops) - q * queries(z)


def summarize(split):
    rows = load(split)
    ct = verify(rows, split)
    names = ARMS if split == "causaldev" else (*ARMS, "A")
    n = len(rows)
    means = {}
    pairs = {}
    for a in names:
        zs = [r["arms"][a] for r in rows]
        means[a] = dict(
            U=float(sum(utility(r, a) for r in rows) / n),
            U_zero_proof_price=float(sum(utility(r, a, q=0) for r in rows) / n),
            by_opp={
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
            root_visits=sum(z["it"] for z in zs),
        )
    for a, b in (
        ("C", "P"),
        ("F", "C"),
        ("B", "P"),
        ("B", "C"),
        *(
            (("A", "P"), ("A", "C"), ("A", "B"), ("A", "F"))
            if split == "causaltest"
            else ()
        ),
    ):
        ds = [utility(r, a) - utility(r, b) for r in rows]
        for r, d in zip(rows, ds):
            x, y = r["arms"][a], r["arms"][b]
            if x["best"] == y["best"]:
                assert d == PRICE * (y["rows"] - x["rows"]) + PROOF_PRICE * (
                    queries(y) - queries(x)
                )
        rng = random.Random(11788)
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
            zero_proof_price=float(
                sum(utility(r, a, q=0) - utility(r, b, q=0) for r in rows) / n
            ),
        )
    oracle = float(sum(max(utility(r, a) for a in ARMS) for r in rows) / n)
    best = max(ARMS, key=lambda a: means[a]["U"])
    out = dict(
        counts=ct,
        means=means,
        pairs=pairs,
        best_fixed=best,
        oracle=oracle,
        headroom=oracle - means[best]["U"],
        source_sha=sha(RUN / (split.upper() + "117.jsonl")),
        scope="two fixed tail opponents averaged per root, stratified conditional pilot, no independent opponent-sample counting",
    )
    write(D / ("SUMMARY_" + split.upper() + "117.json"), out)
    return out


def fit():
    import numpy as np

    rows = load("causaldev")
    data = []
    for r in rows:
        d = ex.decision(r["arms"]["P"])
        if d:
            data.append(
                (
                    d["features"],
                    d["available"],
                    [float(utility(r, a) - utility(r, "P")) for a in "CFB"],
                )
            )
    models = {}
    counts = {}
    for name, idx in (
        ("constant", [0]),
        ("resource", [0, 1, 2, 3]),
        ("joint", list(range(9))),
    ):
        m = []
        for j in range(3):
            x = np.array([x for x, mask, y in data if mask[j + 1]])[:, idx]
            y = np.array([y[j] for x, mask, y in data if mask[j + 1]])
            w = np.linalg.solve(
                x.T @ x + np.diag([0.25] + [2.0] * (len(idx) - 1)), x.T @ y
            )
            full = np.zeros(9)
            full[idx] = w
            m.append(full.tolist())
            counts["CFB"[j]] = len(y)
        models[name] = m
    out = dict(
        n=len(data),
        counts=counts,
        models=models,
        source_sha=sha(RUN / "CAUSALDEV117.jsonl"),
        plan_sha=sha(D / "PLAN117.json"),
        scope="fit on feasible dev actions only, fixed regularization, joint native",
    )
    write(D / "GATELOCK117.json", out)
    path = ROOT / "src/mcts/adaptive117_weights.rs"
    path.write_text(
        "// Development-only paired fit SHA256 "
        + out["source_sha"]
        + "\nconst WEIGHTS:[[f64;9];3]=[\n"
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
    g = read(D / "GATELOCK117.json")
    assert g["source_sha"] == sha(RUN / "CAUSALDEV117.jsonl")
    out = {}
    for name, w in g["models"].items():
        w = np.array(w)
        c = C.Counter()
        us = []
        errs = []
        for r in rows:
            d = ex.decision(r["arms"]["P"])
            if d:
                v = w @ np.array(d["features"])
                a = max(
                    (i for i, m in enumerate(d["available"]) if m),
                    key=lambda i: ([0, *v][i], -i),
                )
                errs.extend(
                    (v[j] - float(utility(r, k) - utility(r, "P"))) ** 2
                    for j, k in enumerate("CFB")
                    if d["available"][j + 1]
                )
                if name == "joint":
                    z = ex.decision(r["arms"]["A"])
                    assert (
                        z["action"] == a
                        and np.max(np.abs(np.array(z["values"]) - v)) < 1e-10
                    )
                k = "PCFB"[a]
            else:
                k = "P"
            c[k] += 1
            us.append(utility(r, k))
            if name == "joint":
                assert utility(r, "A") == utility(r, k)
        out[name] = dict(
            U=float(sum(us) / len(us)), choices=dict(c), mse=float(np.mean(errs))
        )
    write(D / "PREDICTION117.json", out)
    return out
