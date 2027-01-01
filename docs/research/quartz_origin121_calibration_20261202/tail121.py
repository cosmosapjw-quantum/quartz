"""Actual native prefix interventions, distinct common tails and masked utility fit."""

from checkpoint121 import *
import experiment121 as ex
from calibrate121 import bucket, recommendation
from math120 import Frontier, Obligation, score, INF

MODEL = read(D / "MODEL121.json")["table"]
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "oldmath118", ROOT / "docs/research/quartz_origin118_polarity_20261202/math118.py"
)
_old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_old)
solve_goal = _old.solve_goal
from fractions import Fraction as F
import collections as C, random

PRICE = F(1, 128)
PROOF_PRICE = F(1, 4096)
ARMS = ex.ARMS
OPPONENTS = ("TAIL", "OPP")


def queries(z):
    return sum(p["work"]["queries"] for p in (ex.decision(z) or {}).get("proofs", []))


def hits(z):
    return sum(
        p["work"].get("cache_hits121", 0)
        for p in (ex.decision(z) or {}).get("proofs", [])
    )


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
    )
    kind = d.get("polarity118") or 0
    wins = [i for i, a in enumerate(arms) if a["exact"] == 1]
    if wins:
        inc = wins[0]
    elif all(a["exact"] is not None for a in arms):
        inc = max(range(len(arms)), key=lambda i: (arms[i]["exact"], arms[i]["n"], i))
    else:
        inc = max(viable or list(range(len(arms))), key=lambda i: (arms[i]["n"], i))
    if kind >= 7:
        assert d["incumbent119"] == inc
    if kind in (9, 12, 14, 15) and inc in candidates:
        j = candidates.index(inc)
        candidates[0], candidates[j] = candidates[j], candidates[0]
    candidates = candidates[:2]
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
        assert (d["proofs"] or kind in (12, 14, 15)) and all(
            p["index"] in candidates for p in d["proofs"]
        )
        if kind not in (12, 14, 15):
            assert [p["index"] for p in d["proofs"]] == candidates[: len(d["proofs"])]
        a = sum(1 << i for i, x in enumerate(board) if x == pl)
        bb = sum(1 << i for i, x in enumerate(board) if x == -pl)
        exact = [v["exact"] for v in arms]
        for p in d["proofs"]:
            m, i = p["move_idx"], p["index"]
            assert (
                board[m] == 0 and (i not in moves or moves[i] == m) and exact[i] is None
            )
            if check_proof:
                if kind < 7:
                    vv, work = solve_goal(
                        bb, a | (1 << m), p["goal118"], depth=3, cap=64
                    )
                    assert p["value"] == (None if vv is None else -vv), (p, vv)
                    assert p["work"]["queries"] == work.get("queries", 0)
                    assert p["work"].get("forced_skips", 0) == work.get(
                        "forced_skips", 0
                    )
            if p["value"] is not None:
                exact[i] = p["value"]
        if check_proof and kind >= 10:
            replay120(d, a, bb)
        elif check_proof and kind >= 7:
            replay_frontier(d, a, bb, inc)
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


def replay_frontier(d, a, b, inc):
    kind = d["polarity118"]
    cand = d["candidates"]
    n = len(cand)
    actual = {p["index"]: p for p in d["proofs"]}
    trees = [None] * n
    slices = [[] for _ in cand]
    done = [False] * n
    goals = [
        0
        if kind == 7
        else (1 if j == 0 else -1)
        if kind == 8
        else (1 if i == inc else -1)
        for j, i in enumerate(cand)
    ]
    budget = 128
    turn = ordinal = 0
    while budget > 0 and not all(done):
        if kind == 9:
            j = turn % n
            turn += 1
        else:
            j = done.index(False)
        if done[j]:
            continue
        if kind == 9:
            best_lower = max(
                [
                    -1 if x["exact"] is None else int(x["exact"])
                    for x in d["base"]["arms"]
                ]
                + [-t.root.u for t in trees if t is not None]
            )
            if trees[j] is not None and -trees[j].root.l < best_lower:
                done[j] = True
                continue
        assert cand[j] in actual
        p = actual[cand[j]]
        if trees[j] is None:
            trees[j] = Frontier(b, a | 1 << p["move_idx"])
        t = trees[j]
        before = t.queries
        q = (
            min(budget, 16)
            if kind == 9
            else min(64 - before, 16 if before == 0 else 48)
        )
        if not q:
            done[j] = True
            continue
        l, u = t.run(goals[j], q)
        paid = t.queries - before
        bounds = [-u, -l]
        slices[j].append(
            dict(
                ordinal=ordinal,
                goal=goals[j],
                budget=q,
                before=before,
                paid=paid,
                interval=bounds,
            )
        )
        ordinal += 1
        budget -= paid
        if bounds == [1, 1]:
            break
        if l == u:
            done[j] = True
            continue
        if kind == 9:
            if paid < q:
                if goals[j]:
                    goals[j] = 0
                else:
                    done[j] = True
        elif paid < q or t.queries >= 64:
            done[j] = True
    assert set(actual) == {i for i, t in zip(cand, trees) if t is not None}
    for j, t in enumerate(trees):
        if t is None:
            continue
        p = actual[cand[j]]
        assert [
            {
                k: v
                for k, v in x.items()
                if k not in ("work_before120", "work_after120", "score120")
            }
            for x in p["slices119"]
        ] == slices[j], (p["slices119"], slices[j])
        l, u = t.result()
        assert p["interval119"] == [-u, -l] and p["work"]["queries"] == t.queries
        assert p["work"]["forced_skips"] == t.skips


def predict121(arms, i, g, w, before, occ):
    if not 0 < w < INF or arms[i]["exact"] is not None:
        return 0.0, [0.0, 0.0, 0.0, 1.0], 8.0

    def q(a):
        return (
            a["exact"]
            if a["exact"] is not None
            else max(-1.0, min(1.0, a["w"] / (a["n"] + 2)))
        )

    p = MODEL[bucket(g, occ, before, w, q(arms[i]))]
    r = recommendation(arms)
    gain = 0.0
    for j, x in enumerate((-1, 0, 1)):
        h = [dict(t) for t in arms]
        h[i]["exact"] = x
        rp = recommendation(h)
        gain += p[j] * max(0.0, q(h[rp]) - q(h[r]))
    return gain / p[4], p[:4], p[4]


def replay120(d, a, b):
    kind = d["polarity118"]
    cand = d["candidates"]
    n = len(cand)
    actual = {p["index"]: p for p in d["proofs"]}
    trees = [None] * n
    slices = [[] for _ in cand]
    done = [False] * n
    budget = 128
    ordinal = 0
    memo = set()
    hits = C.Counter()
    miss = C.Counter()
    occ = (a | b).bit_count()
    while budget > 0:
        arms = [dict(x) for x in d["base"]["arms"]]
        for j, t in enumerate(trees):
            if t is not None and t.root.l == t.root.u:
                arms[cand[j]]["exact"] = -t.root.l
        if any(x["exact"] == 1 for x in arms):
            break
        pick = None
        pred = None
        if kind >= 14:
            if budget < 8:
                break
            best = 1 / 4096
            for j, i in enumerate(cand):
                pair = trees[j].pair() if trees[j] is not None else (1, 1)
                before = trees[j].queries if trees[j] is not None else 0
                for k, g in enumerate((1, -1)):
                    v, p, c = predict121(arms, i, g, pair[k], before, occ)
                    if v > best:
                        best = v
                        pick = (j, g, 8, v)
                        pred = (p, c)
        elif kind == 12:
            best = 1 / 4096
            for j, i in enumerate(cand):
                pair = trees[j].pair() if trees[j] is not None else (1, 1)
                for k, g in enumerate((1, -1)):
                    v = score(arms, i, g, pair[k])
                    if v > best:
                        best = v
                        pick = (j, g, min(budget, 8), v)
        else:
            for j in range(n):
                if done[j]:
                    continue
                pair = trees[j].pair() if trees[j] is not None else (1, 1)
                g = 1 if j == 0 else -1
                need = pair[int(g == -1)]
                before = trees[j].queries if trees[j] is not None else 0
                if need == 0 or need >= INF or before >= 64:
                    done[j] = True
                    continue
                pick = (j, g, min(64 - before, 16 if before == 0 else 48), None)
                break
        if pick is None:
            break
        j, g, q, s = pick
        i = cand[j]
        assert i in actual
        p = actual[i]
        if trees[j] is None:
            trees[j] = Obligation(b, a | 1 << p["move_idx"])
        t = trees[j]
        before = t.queries
        wb = t.pair()
        l, u = t.run(g, q)
        paid = t.queries - before
        wa = t.pair()
        assert 0 < paid <= budget
        if kind in (13, 15):
            for tr in t.trace[before:]:
                key = tuple(tr[:2])
                if key in memo:
                    hits[j] += 1
                else:
                    miss[j] += 1
                    memo.add(key)
        rec = dict(
            ordinal=ordinal,
            goal=g,
            budget=q,
            before=before,
            paid=paid,
            interval=[-u, -l],
            work_before120=list(wb),
            work_after120=list(wa),
        )
        ar = p["slices119"][len(slices[j])]
        assert {
            k: v for k, v in ar.items() if k not in ("score120", "prob121", "cost121")
        } == rec, (ar, rec)
        if s is None:
            assert ar["score120"] is None
        else:
            assert abs(ar["score120"] - s) < 1e-10
        if pred is None:
            assert ar["prob121"] is None and ar["cost121"] is None
        else:
            assert (
                all(abs(x - y) < 1e-10 for x, y in zip(ar["prob121"], pred[0]))
                and abs(ar["cost121"] - pred[1]) < 1e-10
            )
        slices[j].append(rec)
        ordinal += 1
        budget -= paid
        if l == u == -1:
            break
    assert set(actual) == {i for i, t in zip(cand, trees) if t is not None}
    for j, t in enumerate(trees):
        if t is None:
            continue
        p = actual[cand[j]]
        l, u = t.result()
        assert len(p["slices119"]) == len(slices[j])
        assert p["interval119"] == [-u, -l] and p["work"]["queries"] == t.queries
        assert p["work"]["forced_skips"] == t.skips
        assert p["trace120"] == [list(q[:3]) for q in t.trace]
        assert (
            p["work"]["cache_hits121"] == hits[j]
            and p["work"]["cache_misses121"] == miss[j]
        )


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

    p = read(D / "PLAN121.json")
    panel = p["panels"][split]
    assert sha(panel["path"]) == panel["sha256"] and sha(ex.EV) == p["model"]["sha256"]
    binary = ex.NEW
    names = ARMS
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
    f = RUN / (split.upper() + "121.jsonl")
    assert not f.exists()
    write(
        RUN / (split.upper() + "_MANIFEST121.json"),
        dict(
            plan_sha=sha(D / "PLAN121.json"),
            binary_sha=sha(binary),
            model_sha=sha(ex.EV),
            script_sha=sha(Path(__file__)),
            opening_sha=panel["sha256"],
            specs=ex.SPECS,
            root_manifests={a: s.manifest_hash for a, s in sides.items()},
            tail_manifests={a: s.manifest_hash for a, s in tails.items()},
        ),
    )
    rng = random.Random(1218 if split == "causaldev" else 1219)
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
                    ex.prefix(arms["X"], z)
                assert len({z["rows"] for z in arms.values()}) == 1
                ex.parity(arms["T"], arms["K"])
                ex.parity(arms["C"], arms["H"])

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
                    "ROOT121",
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
    return [json.loads(l) for l in (RUN / (s.upper() + "121.jsonl")).open()]


def verify(rows, split):
    panel = read(D / "PLAN121.json")["panels"][split]
    assert [r["opening"] for r in rows] == read(panel["path"])["openings"]
    names = ARMS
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
            ex.prefix(r["arms"]["X"], z)
        assert len({z["rows"] for z in r["arms"].values()}) == 1
        ex.parity(r["arms"]["T"], r["arms"]["K"])
        ex.parity(r["arms"]["C"], r["arms"]["H"])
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
    names = ARMS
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
            cache_hits=sum(map(hits, zs)),
            physical_queries=sum(queries(z) - hits(z) for z in zs),
            proof_certificates=sum(
                p["value"] is not None
                for z in zs
                for p in (ex.decision(z) or {}).get("proofs", [])
            ),
            proof_wins=sum(
                p["value"] == 1
                for z in zs
                for p in (ex.decision(z) or {}).get("proofs", [])
            ),
            proof_losses=sum(
                p["value"] == -1
                for z in zs
                for p in (ex.decision(z) or {}).get("proofs", [])
            ),
            window_work=sum(
                sum(
                    p["work"].get(k, 0)
                    for k in (
                        "terminal_window_visits",
                        "classification_window_visits",
                        "e5_window_visits",
                    )
                )
                for z in zs
                for p in (ex.decision(z) or {}).get("proofs", [])
            ),
            forced_skips=sum(
                p["work"].get("forced_skips", 0)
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
    for a, b in (("K", "T"), ("C", "A"), ("C", "T"), ("C", "X"), ("H", "C")):
        ds = [utility(r, a) - utility(r, b) for r in rows]
        for r, d in zip(rows, ds):
            x, y = r["arms"][a], r["arms"][b]
            if x["best"] == y["best"]:
                assert d == PRICE * (y["rows"] - x["rows"]) + PROOF_PRICE * (
                    queries(y) - queries(x)
                )
        rng = random.Random(12188)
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
        source_sha=sha(RUN / (split.upper() + "121.jsonl")),
        scope="two fixed tail opponents averaged per root, stratified conditional pilot, no independent opponent-sample counting",
    )
    write(D / ("SUMMARY_" + split.upper() + "121.json"), out)
    return out
