"""Actual identical-prefix native comparison and independently replayed guards."""

from checkpoint124 import *
import experiment124 as ex

sys.path.insert(0, str(P123))
import panel123 as prev
from math124 import Obligation, INF, VALUES, recommendation, outcomes, redundant
from fractions import Fraction as F
import collections as C, random

PRICE = F(1, 128)
PROOF = F(1, 4096)
OPPONENTS = ("T", "X")


def queries(z):
    return prev.queries(z)


def mask(vs):
    return sum(1 << VALUES.index(v) for v in vs)


def table_nodes(z):
    return sum(
        p["work"].get("table_nodes124", 0)
        for p in (ex.decision(z) or {}).get("proofs", [])
    )


def full_table_nodes(z):
    n = 0
    for p in (ex.decision(z) or {}).get("proofs", []):
        for s in p["slices119"]:
            n += sum(
                max(1, s["before"] + j)
                for j in range(s["paid"] + int(s["paid"] < s["budget"]))
            )
    return n


def features(z, board, pl, alias):
    d = ex.decision(z)
    r = ex.receipt(z)
    if not d:
        return
    if alias in "TX":
        prev.features(z, board, pl, alias)
        return
    arms = [dict(x) for x in d["base"]["arms"]]
    b = d["base"]
    assert b["legal"] == sum(x == 0 for x in board)
    cand = sorted(
        (i for i, x in enumerate(arms[: b["visible"]]) if x["exact"] is None),
        key=lambda i: (arms[i]["n"], i),
        reverse=True,
    )[:2]
    assert cand == d["candidates"] and d["incumbent119"] == recommendation(arms)
    assert d["action"] == (3 if cand else 0)
    a = sum(1 << i for i, x in enumerate(board) if x == pl)
    bb = sum(1 << i for i, x in enumerate(board) if x == -pl)
    draw = (a | bb).bit_count() + 4 >= 49
    ps = d["proofs"]
    checks = []
    ordinal = 0
    total = 0
    moves = {x["arm"]: x["move_idx"] for x in r["steps"]}
    for j, i in enumerate(cand):
        if any(x["exact"] == 1 for x in arms):
            break
        assert total < len(ps)
        p = ps[total]
        total += 1
        assert p["index"] == i
        m = p["move_idx"]
        assert not board[m] and (i not in moves or moves[i] == m)
        t = Obligation(bb, a | 1 << m)
        g = 1 if j == 0 else -1
        slices = []
        nodes = attempts = 0
        stop = False
        for quantum in (16, 48):
            wb = t.pair()
            need = wb[int(g == -1)]
            if need == 0 or need >= INF:
                break
            before = t.queries
            if before and alias in "KI":
                vs = outcomes(t, 64 - before)
                suffix = cand[j + 1] if j + 1 < len(cand) else None
                ws = (
                    [None, -1, 1] + ([0] if draw else [])
                    if suffix is not None
                    else [None]
                )
                why = (
                    1
                    if vs == [None]
                    else redundant(arms, i, vs, suffix, ws)
                    if alias == "I"
                    else 0
                )
                stop = why == 2 and 1 in vs and suffix is not None
                checks.append(
                    dict(
                        index=i,
                        before=before,
                        work=list(wb),
                        possible=mask(vs),
                        suffix=suffix,
                        suffix_possible=mask(ws),
                        reason=why,
                        stop_suffix=stop,
                    )
                )
                if why:
                    break
            l, u = t.run(g, quantum)
            paid = t.queries - before
            assert paid > 0
            nodes += max(1, before) + sum(
                (q[0] | q[1]).bit_count() - (a | bb).bit_count()
                for q in t.trace[before:]
            )
            attempts += paid + int(paid < quantum)
            slices.append(
                dict(
                    ordinal=ordinal,
                    goal=g,
                    budget=quantum,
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
            ordinal += 1
            if l == u:
                break
        l, u = t.result()
        v = -l if l == u else None
        assert (
            p["trace120"] == [list(q[:3]) for q in t.trace] and p["slices119"] == slices
        )
        assert (
            p["value"] == v
            and p["interval119"] == [-u, -l]
            and p["work"]["queries"] == t.queries
            and p["work"]["forced_skips"] == t.skips
        )
        assert (
            p["work"]["table_nodes124"] == nodes
            and p["work"]["table_checks124"] == attempts
        ), (p["work"], nodes, attempts)
        if v is not None:
            arms[i]["exact"] = v
        if stop:
            break
    assert total == len(ps) and checks == d["checks124"]
    idx = recommendation(arms)
    assert r["recommended_idx"] == idx
    if idx in moves:
        assert z["best"] == moves[idx]


def common(row):
    zs = row["arms"]
    t = zs["T"]
    for z in zs.values():
        ex.prefix(t, z)
        assert t["rows"] == z["rows"]
    for a in "WKI":
        z = zs[a]
        assert z["best"] == t["best"] and queries(z) <= queries(t)
        x, y = ex.decision(t), ex.decision(z)
        if not x or not y:
            assert not x and not y
            continue
        assert x["candidates"] == y["candidates"]
        assert ex.receipt(t)["recommended_idx"] == ex.receipt(z)["recommended_idx"]
        if a in "WK":
            assert len(x["proofs"]) == len(y["proofs"])
        for p, q in zip(x["proofs"], y["proofs"]):
            assert p["index"] == q["index"] and p["move_idx"] == q["move_idx"]
            assert (
                p["trace120"][: len(q["trace120"])] == q["trace120"]
                and p["slices119"][: len(q["slices119"])] == q["slices119"]
            )
            if a in "WK":
                assert p["value"] == q["value"]
            if a == "W":
                assert (
                    p["trace120"] == q["trace120"]
                    and p["interval119"] == q["interval119"]
                    and p["slices119"] == q["slices119"]
                )


def tail(board, first, own, opp):
    return prev.tail(board, first, own, opp)


def source_bank(split):
    f = RUN / ("BEHAV" + ("DEV" if split == "causaldev" else "TEST") + "124.jsonl")
    return {g["opening_id"]: g for g in map(json.loads, f.open()) if g["x_black"]}


def run(split, binary):
    import numpy as np, torch

    p = read(D / "PLAN124.json")
    panel = read(D / "REACH124.json")[split]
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
    sides = {a: ex.b.Side(ex.SPECS[a], "X1") for a in ex.ARMS}
    tails = {o: ex.b.Side(ex.SPECS[o], "X1") for o in OPPONENTS}
    f = RUN / (split.upper() + "124.jsonl")
    assert not f.exists()
    bank = source_bank(split)
    write(
        RUN / (split.upper() + "_MANIFEST124.json"),
        dict(
            plan_sha=sha(D / "PLAN124.json"),
            binary_sha=sha(binary),
            model_sha=sha(ex.EV),
            opening_sha=panel["sha256"],
            names=list(ex.ARMS),
            root_manifests={a: s.manifest_hash for a, s in sides.items()},
            tail_manifests={a: s.manifest_hash for a, s in tails.items()},
        ),
    )
    rng = random.Random(1248 if split == "causaldev" else 1249)
    try:
        with f.open("w") as o:
            for q in read(panel["path"])["openings"]:
                b = np.zeros(49, dtype=np.int8)
                for i, m in enumerate(q["moves"]):
                    b[m] = 1 if i % 2 == 0 else -1
                order = list(ex.ARMS)
                rng.shuffle(order)
                arms = {}
                for a in order:
                    z = sides[a].move(b, 1)
                    ex.audit(z, a)
                    assert not b[z["best"]]
                    features(z, b, 1, a)
                    arms[a] = z
                row = dict(opening=q, arms=arms)
                common(row)
                ts = {o: {} for o in OPPONENTS}
                for opp in OPPONENTS:
                    for a in ex.ARMS:
                        m = arms[a]["best"]
                        if str(m) not in ts[opp]:
                            ts[opp][str(m)] = tail(b, m, tails["T"], tails[opp])
                row["tails"] = ts
                prev.source_parity(row, bank[q["family"]])
                o.write(json.dumps(row, separators=(",", ":")) + "\n")
                o.flush()
                print(
                    "ROOT124",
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
    return [json.loads(l) for l in (RUN / (s.upper() + "124.jsonl")).open()]


def verify(rows, split):
    panel = read(D / "REACH124.json")[split]
    assert [r["opening"] for r in rows] == read(panel["path"])["openings"]
    ct = C.Counter()
    bank = source_bank(split)
    for r in rows:
        b = [0] * 49
        for i, m in enumerate(r["opening"]["moves"]):
            assert not b[m]
            b[m] = 1 if i % 2 == 0 else -1
        assert set(r["arms"]) == set(ex.ARMS)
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
        common(r)
        prev.source_parity(r, bank[r["opening"]["family"]])
        ct["baseline_suffix_parity"] += 1
        for o in OPPONENTS:
            assert set(r["tails"][o]) == {str(z["best"]) for z in r["arms"].values()}
            for m, t in r["tails"][o].items():
                prev.validate_tail(t, b, int(m), o)
                ct.update(
                    tails=1,
                    tail_moves=len(t["moves"]),
                    tail_rows=t["own"] + t["opp"],
                    tail_queries=t["own_proof"] + t["opp_proof"],
                )
    return dict(ct)


def utility(r, a, o=None, p=PRICE, q=PROOF):
    return prev.utility(r, a, o, p, q)


def summarize(split):
    rows = load(split)
    ct = verify(rows, split)
    n = len(rows)
    means = {}
    pairs = {}
    for a in ex.ARMS:
        zs = [r["arms"][a] for r in rows]
        checks = [c for z in zs for c in (ex.decision(z) or {}).get("checks124", [])]
        means[a] = dict(
            U=float(sum(utility(r, a) for r in rows) / n),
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
            guard_ms=sum(
                (ex.decision(z) or {}).get("guard_ns124", 0) / 1e6 for z in zs
            ),
            work_table_nodes=sum(
                table_nodes(z) if a in "WKI" else full_table_nodes(z) if a == "T" else 0
                for z in zs
            ),
            checks=len(checks),
            cut_bound=sum(c["reason"] == 1 for c in checks),
            cut_readout=sum(c["reason"] == 2 for c in checks),
            cut_suffix=sum(c["stop_suffix"] for c in checks),
        )
    for a, b in (("W", "T"), ("K", "W"), ("I", "K"), ("I", "T"), ("I", "X")):
        ds = [utility(r, a) - utility(r, b) for r in rows]
        for r, d in zip(rows, ds):
            x, y = r["arms"][a], r["arms"][b]
            if x["best"] == y["best"]:
                assert d == PRICE * (y["rows"] - x["rows"]) + PROOF * (
                    queries(y) - queries(x)
                )
        rng = random.Random(12488)
        boot = sorted(float(sum(rng.choice(ds) for _ in ds) / n) for _ in range(2000))
        pairs[a + "__" + b] = dict(
            mean=float(sum(ds) / n),
            ci=[boot[50], boot[1950]],
            same=sum(r["arms"][a]["best"] == r["arms"][b]["best"] for r in rows),
            positive=sum(x > 0 for x in ds),
            negative=sum(x < 0 for x in ds),
        )
    out = dict(
        counts=ct,
        means=means,
        pairs=pairs,
        source_sha=sha(RUN / (split.upper() + "124.jsonl")),
        scope="actual reached root T readout parity; identical T continuation costs, full physical NN and logical proof counts",
    )
    write(D / ("SUMMARY_" + split.upper() + "124.json"), out)
    return out


def witness():
    import numpy as np, torch
    from fractions import Fraction

    raw = read(RUN123 / "TELESCOPE123.json")
    g = next(x for x in raw["games"] if x["opening_id"] == "O4_00_12_04_28")
    idx = next(x["index"] for x in g["trace"] if Fraction(*x["adv"]) < 0)
    game = next(
        g
        for g in map(json.loads, (RUN123 / "arena/B__X.jsonl").open())
        if g["x_black"] and g["opening_id"] == "O4_00_12_04_28"
    )
    h = list(map(int, g["opening_id"].split("_")[1:])) + [
        z["best"] for z in game["moves"][:idx]
    ]
    b = np.zeros(49, dtype=np.int8)
    for i, m in enumerate(h):
        b[m] = 1 if i % 2 == 0 else -1
    ex.prepare()
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(ex.NEW)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    sides = {a: ex.b.Side(ex.SPECS[a], "X1") for a in ex.ARMS}
    sides["B"] = ex.b.Side("B123_t1@32", "X1")
    try:
        out = {a: s.move(b, 1) for a, s in sides.items()}
    finally:
        for s in sides.values():
            s.close()
    for a in ex.ARMS:
        ex.audit(out[a], a)
        features(out[a], b, 1, a)
    assert out["B"]["best"] == game["moves"][idx]["best"]
    assert out["B"]["best"] != out["T"]["best"]
    common(dict(arms={a: out[a] for a in ex.ARMS}))
    write(
        RUN / "WITNESS124.json",
        dict(
            moves=h,
            arms=out,
            source_sha=sha(RUN123 / "TELESCOPE123.json"),
            scope="previous negative-advantage witness only, not independent",
        ),
    )
    return dict(
        board=h,
        choices={
            a: dict(move=z["best"], queries=queries(z), rows=z["rows"])
            for a, z in out.items()
        },
        scope="historical diagnostic only",
    )
