"""Complete native computation interventions, not fitted certificate surrogates."""

from checkpoint122 import *
import experiment122 as ex

sys.path.insert(0, str(P121))
import tail121 as old
from math120 import Obligation, recommendation, INF
from fractions import Fraction as F
import collections as C, random, math

PRICE = F(1, 128)
PROOF = F(1, 4096)
OPPONENTS = ("TAIL", "OPP")
FIXED = ex.FIXED


def queries(z):
    return sum(p["work"]["queries"] for p in (ex.decision(z) or {}).get("proofs", []))


def state_bin(z):
    d = ex.decision(z)
    if not d:
        return 0
    b = d["base"]
    return 2 * int(49 - b["legal"] > 8) + int(b["features"][3] > 0.125)


def uniform(a, b):
    m = (1 << 64) - 1
    x = a ^ ((b << 29 | b >> 35) & m) ^ 0x9E3779B97F4A7C15
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & m
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & m
    x ^= x >> 31
    return (x >> 11) / 2**53


def draw(p, u):
    c = 0.0
    for i, x in enumerate(p):
        c += x
        if u < c:
            return i
    return 7


def chosen(z, a, board, pl, model=None):
    if a in FIXED:
        return a
    d = ex.decision(z)
    if not d:
        return "S"
    k = state_bin(z)
    assert d["bin122"] == k
    m = model or read(D / "MODEL122.json")
    aa = sum(1 << j for j, x in enumerate(board) if x == pl)
    bb = sum(1 << j for j, x in enumerate(board) if x == -pl)
    j = m["choice"][k] if a == "E" else draw(m["dist"][k], uniform(aa, bb))
    assert d["choice122"] == j
    return FIXED[j]


def proof_replay(p, a, b, i, m, g, n, ordinal):
    t = Obligation(b, a | 1 << m)
    slices = []
    for j in range(n):
        wb = t.pair()
        need = wb[int(g == -1)]
        if not 0 < need < INF:
            break
        before = t.queries
        l, u = t.run(g, 8)
        paid = t.queries - before
        assert 0 < paid <= 8
        slices.append(
            dict(
                ordinal=ordinal + j,
                goal=g,
                budget=8,
                before=before,
                paid=paid,
                interval=[-u, -l],
                work_before120=list(wb),
                work_after120=list(t.pair()),
                score120=None,
                prob121=None,
                cost121=None,
            )
        )
        if l == u:
            break
    l, u = t.result()
    assert p["index"] == i and p["move_idx"] == m and p["slices119"] == slices
    assert p["trace120"] == [list(x[:3]) for x in t.trace]
    assert p["value"] == (-l if l == u else None) and p["interval119"] == [-u, -l]
    assert p["work"]["queries"] == t.queries and p["work"]["forced_skips"] == t.skips
    return p["value"]


def features(z, board, pl, alias):
    d = ex.decision(z)
    r = ex.receipt(z)
    if not d:
        return
    actual = chosen(z, alias, board, pl)
    b = d["base"]
    arms = b["arms"]
    k = state_bin(z)
    assert b["legal"] == sum(x == 0 for x in board)
    if alias not in "XT":
        assert d["bin122"] == k and d["choice122"] == FIXED.index(actual)
    if actual in "XT":
        old.features(z, board, pl)
        return
    assert d["polarity118"] == ex.KINDS[actual]
    n = C.Counter()
    w = C.Counter()
    paid = C.Counter()
    moves = {}
    for s in r["steps"][:16]:
        i = s["arm"]
        n[i] += 1
        w[i] += s["reward"]
        paid[i] += s["nn"]
        moves[i] = s["move_idx"]
    assert b["paid"] == r["initial_paid"] + sum(paid.values())
    for i, t in enumerate(arms):
        assert n[i] == t["n"] and abs(w[i] - t["w"]) < 1e-8 and paid[i] == t["paid"]
    inc = recommendation(arms)
    assert inc == d["incumbent119"]
    cand = sorted(
        (i for i, t in enumerate(arms[: b["visible"]]) if t["exact"] is None),
        key=lambda i: (arms[i]["n"], i),
        reverse=True,
    )
    if actual in "RVFD" and inc in cand:
        j = cand.index(inc)
        cand[0], cand[j] = cand[j], cand[0]
    cand = cand[:2]
    assert cand == d["candidates"]
    rival = next((i for i in cand if i != inc), None)
    expected = (
        0
        if actual == "S"
        else 1
        if actual == "L"
        else 3
        if (rival is not None if actual == "V" else inc in cand)
        else 0
    )
    assert d["action"] == expected
    ps = d["proofs"]
    if expected == 3:
        aa = sum(1 << i for i, x in enumerate(board) if x == pl)
        bb = sum(1 << i for i, x in enumerate(board) if x == -pl)
        i = rival if actual == "V" else inc
        g = -1 if actual == "V" else 1
        assert ps and ps[0]["index"] == i
        mv = ps[0]["move_idx"]
        assert board[mv] == 0 and (i not in moves or moves[i] == mv)
        v = proof_replay(ps[0], aa, bb, i, mv, g, 2 if actual == "F" else 1, 0)
        need2 = actual == "D" and v != 1 and rival is not None
        assert len(ps) == 1 + need2
        if need2:
            mv = ps[1]["move_idx"]
            assert board[mv] == 0 and (rival not in moves or moves[rival] == mv)
            proof_replay(ps[1], aa, bb, rival, mv, -1, 1, 1)
        h = [dict(t) for t in arms]
        for p in ps:
            if p["value"] is not None:
                h[p["index"]]["exact"] = p["value"]
        idx = recommendation(h)
        assert r["recommended_idx"] == idx
        if idx in moves:
            assert z["best"] == moves[idx]
    else:
        assert not ps
        if expected == 0:
            assert r["recommended_idx"] == inc
            if inc in moves:
                assert z["best"] == moves[inc]


def sem(z):
    r = ex.receipt(z)
    d = ex.decision(z)
    ps = [
        {k: v for k, v in p.items() if k != "elapsed_ns"}
        for p in (d or {}).get("proofs", [])
    ]
    return (
        [z[k] for k in ("best", "rows", "it", "ec", "v")],
        r["steps"] if r else None,
        ps,
    )


def common(row, names):
    zs = row["arms"]
    for z in zs.values():
        ex.prefix(zs["S"], z)

    def first(z):
        p = (ex.decision(z) or {}).get("proofs", [])
        if not p:
            return None
        return p[0]["slices119"][0], p[0]["trace120"][: p[0]["slices119"][0]["paid"]]

    assert first(zs["R"]) == first(zs["F"]) == first(zs["D"])
    b = [0] * 49
    for j, m in enumerate(row["opening"]["moves"]):
        b[m] = 1 if j % 2 == 0 else -1
    for a in ("E", "G"):
        if a in names:
            assert sem(zs[a]) == sem(zs[chosen(zs[a], a, b, 1)])


def validate_tail(t, board, m):
    b = board.copy()
    assert not b[m]
    b[m] = 1
    assert t["first"] == m
    win = 1 if ex.b.winner_after(b, m, 1) else 0
    own = opp = 0
    for j, x in enumerate(t["moves"]):
        pl = 1 if j % 2 else -1
        z = x["receipt"]
        mv = z["best"]
        assert (
            not win
            and x["player"] == pl
            and not b[mv]
            and z["rows"] == z["ec"]
            and not z.get("server_restart")
        )
        if pl == 1:
            own += z["rows"]
        else:
            opp += z["rows"]
        b[mv] = pl
        if ex.b.winner_after(b, mv, pl):
            win = pl
            assert j == len(t["moves"]) - 1
    assert win or all(b)
    assert (win, own, opp) == (t["Y"], t["own"], t["opp"])


def run(split, binary, names):
    import numpy as np, torch

    p = read(D / "PLAN122.json")
    panel = p["panels"][split]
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
    f = RUN / (split.upper() + "122.jsonl")
    assert not f.exists()
    write(
        RUN / (split.upper() + "_MANIFEST122.json"),
        dict(
            plan_sha=sha(D / "PLAN122.json"),
            binary_sha=sha(binary),
            model_sha=sha(ex.EV),
            opening_sha=panel["sha256"],
            names=list(names),
            root_manifests={a: s.manifest_hash for a, s in sides.items()},
            tail_manifests={a: s.manifest_hash for a, s in tails.items()},
        ),
    )
    rng = random.Random(1228 if split == "causaldev" else 1229)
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
                    features(z, b, 1, a)
                    arms[a] = z
                row = dict(opening=q, arms=arms)
                common(row, names)
                ts = {o: {} for o in OPPONENTS}
                for opp in OPPONENTS:
                    for a in names:
                        m = arms[a]["best"]
                        if str(m) not in ts[opp]:
                            ts[opp][str(m)] = old.tail(b, m, tails["TAIL"], tails[opp])
                row["tails"] = ts
                o.write(json.dumps(row, separators=(",", ":")) + "\n")
                o.flush()
                print(
                    "ROOT122",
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
    return [json.loads(l) for l in (RUN / (s.upper() + "122.jsonl")).open()]


def verify(rows, split):
    panel = read(D / "PLAN122.json")["panels"][split]
    assert [r["opening"] for r in rows] == read(panel["path"])["openings"]
    names = FIXED if split == "causaldev" else ex.ARMS
    ct = C.Counter()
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
        for o in OPPONENTS:
            assert set(r["tails"][o]) == {str(z["best"]) for z in r["arms"].values()}
            for m, t in r["tails"][o].items():
                validate_tail(t, b, int(m))
                ct.update(
                    tails=1, tail_moves=len(t["moves"]), tail_rows=t["own"] + t["opp"]
                )
    return dict(ct)


def utility(r, a, o=None, p=PRICE, q=PROOF):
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
    names = FIXED if split == "causaldev" else ex.ARMS
    n = len(rows)
    means = {}
    pairs = {}
    for a in names:
        zs = [r["arms"][a] for r in rows]
        means[a] = dict(
            U=float(sum(utility(r, a) for r in rows) / n),
            U_zero_proof_price=float(sum(utility(r, a, q=0) for r in rows) / n),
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
    comps = [
        (a, b)
        for a, b in (
            ("L", "S"),
            ("R", "S"),
            ("V", "S"),
            ("F", "R"),
            ("D", "R"),
            ("D", "V"),
            ("T", "X"),
        )
    ]
    if split != "causaldev":
        comps += [(a, b) for a in "EG" for b in "STX"]
    for a, b in comps:
        ds = [utility(r, a) - utility(r, b) for r in rows]
        for r, d in zip(rows, ds):
            x, y = r["arms"][a], r["arms"][b]
            if x["best"] == y["best"]:
                assert d == PRICE * (y["rows"] - x["rows"]) + PROOF * (
                    queries(y) - queries(x)
                )
        rng = random.Random(12288)
        strata = {
            k: [d for d, r in zip(ds, rows) if r["opening"]["depth"] == k]
            for k in (4, 6, 8, 10, 12, 14)
        }
        boot = sorted(
            float(sum(rng.choice(v) for v in strata.values() for _ in v) / n)
            for _ in range(2000)
        )
        pairs[a + "__" + b] = dict(
            mean=float(sum(ds) / n),
            ci=[boot[50], boot[1950]],
            same=sum(r["arms"][a]["best"] == r["arms"][b]["best"] for r in rows),
            positive=sum(x > 0 for x in ds),
            negative=sum(x < 0 for x in ds),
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
        source_sha=sha(RUN / (split.upper() + "122.jsonl")),
        scope="paired full-panel finite root utilities; two opponents averaged; actual macro costs",
    )
    write(D / ("SUMMARY_" + split.upper() + "122.json"), out)
    return out
