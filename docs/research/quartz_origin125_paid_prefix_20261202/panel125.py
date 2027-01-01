"""Actual identical-prefix native comparison and independently replayed guards."""

from checkpoint125 import *
import experiment125 as ex

sys.path.insert(0, str(P124))
import panel124 as ref
from math125 import stable, rank, invariant, rec
from fractions import Fraction as F
import collections as C, random

PRICE = F(1, 128)
PROOF = F(1, 4096)
OPPONENTS = ("W", "X")


def queries(z):
    return ref.queries(z)


def features(z, board, pl, alias):
    d = ex.decision(z)
    r = ex.receipt(z)
    if not d:
        return
    ref.features(z, board, pl, alias if alias in "WX" else "W")
    if alias in "WX":
        return
    log = r["prefix125"]
    arms = d["base"]["arms"]
    legal = d["base"]["legal"]
    n = z["it"]
    assert log["stop_at"] == n and len(log["purchases"]) == len(d["proofs"])
    assert not log["certified"] if alias == "H" else log["certified"] == (n < 16)
    a = [dict(x, n=0) for x in arms]
    bought = []
    checks = 0
    end = 8 if alias == "H" else 16
    for t, x in enumerate(r["steps"], 1):
        a[x["arm"]]["n"] += 1
        if alias == "H" and t < end:
            continue
        # Full edge set known before this visit's next decision.
        visible = r["steps"][t]["visible"] if t < n else d["base"]["visible"]
        full = visible == legal == len(a)
        if t < end and not full:
            continue
        checks += 1
        u = rank(a) if full else rank(a[:visible])
        k = len(u) if t == end else stable(a, end - t)[1]
        lim = 0 if alias == "E" and k != len(u) else k
        assert [p["index"] for p in bought] == u[: len(bought)]
        while len(bought) < lim and not any(p["value"] == 1 for p in bought):
            j = len(bought)
            p = d["proofs"][j]
            v = log["purchases"][j]
            assert v == dict(at=t, rank=j, index=u[j], stable=k) and p["index"] == u[j]
            bought.append(p)
        h = [dict(v) for v in a]
        for p in bought:
            if p["value"] is not None:
                h[p["index"]]["exact"] = p["value"]
        safe = full and (
            any(p["value"] == 1 for p in bought)
            or (len(bought) == len(u) and k == len(u) and invariant(h, end - t))
        )
        if t == n:
            assert t == end or safe
            assert rec(h) == r["recommended_idx"]
        else:
            assert t != end and not safe
    assert len(bought) == len(d["proofs"]) and log["checks"] == checks


def semproof(z):
    return [
        {k: v for k, v in p.items() if k != "elapsed_ns"}
        for p in (ex.decision(z) or {}).get("proofs", [])
    ]


def common(row):
    zs = row["arms"]
    w = zs["W"]
    for z in zs.values():
        ex.prefix(w, z)
    for a in "EF":
        z = zs[a]
        assert z["best"] == w["best"] and z["rows"] <= w["rows"] and z["it"] <= w["it"]
        assert semproof(z) == semproof(w)
        if ex.receipt(w) and ex.receipt(z):
            assert w["rows"] - z["rows"] == sum(
                t["nn"] for t in ex.receipt(w)["steps"][z["it"] :]
            )
    assert zs["F"]["it"] <= zs["E"]["it"] and zs["F"]["rows"] <= zs["E"]["rows"]


def tail(board, first, own, opp):
    return ref.prev.tail(board, first, own, opp)


def source_bank(split):
    f = RUN / ("BEHAV" + ("DEV" if split == "causaldev" else "TEST") + "125.jsonl")
    return {g["opening_id"]: g for g in map(json.loads, f.open()) if g["x_black"]}


def run(split, binary):
    import numpy as np, torch

    p = read(D / "PLAN125.json")
    panel = read(D / "REACH125.json")[split]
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
    f = RUN / (split.upper() + "125.jsonl")
    assert not f.exists()
    bank = source_bank(split)
    write(
        RUN / (split.upper() + "_MANIFEST125.json"),
        dict(
            plan_sha=sha(D / "PLAN125.json"),
            binary_sha=sha(binary),
            model_sha=sha(ex.EV),
            opening_sha=panel["sha256"],
            names=list(ex.ARMS),
            root_manifests={a: s.manifest_hash for a, s in sides.items()},
            tail_manifests={a: s.manifest_hash for a, s in tails.items()},
        ),
    )
    rng = random.Random(1258 if split == "causaldev" else 1259)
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
                            ts[opp][str(m)] = tail(b, m, tails["W"], tails[opp])
                row["tails"] = ts
                ref.prev.source_parity(
                    dict(row, arms=dict(row["arms"], T=row["arms"]["W"])),
                    bank[q["family"]],
                )
                o.write(json.dumps(row, separators=(",", ":")) + "\n")
                o.flush()
                print(
                    "ROOT125",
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
    return [json.loads(l) for l in (RUN / (s.upper() + "125.jsonl")).open()]


def verify(rows, split):
    panel = read(D / "REACH125.json")[split]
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
        ref.prev.source_parity(
            dict(r, arms=dict(r["arms"], T=r["arms"]["W"])),
            bank[r["opening"]["family"]],
        )
        ct["baseline_suffix_parity"] += 1
        for o in OPPONENTS:
            assert set(r["tails"][o]) == {str(z["best"]) for z in r["arms"].values()}
            for m, t in r["tails"][o].items():
                ref.prev.prev.validate_tail(t, b, int(m))
                ct.update(
                    tails=1,
                    tail_moves=len(t["moves"]),
                    tail_rows=t["own"] + t["opp"],
                    tail_queries=t["own_proof"] + t["opp_proof"],
                )
    return dict(ct)


def utility(r, a, o=None, p=PRICE, q=PROOF):
    return sum(
        F(r["tails"][x][str(r["arms"][a]["best"])]["Y"])
        - p * (r["arms"][a]["rows"] + r["tails"][x][str(r["arms"][a]["best"])]["own"])
        - q
        * (
            queries(r["arms"][a])
            + r["tails"][x][str(r["arms"][a]["best"])]["own_proof"]
        )
        for x in ((o,) if o else OPPONENTS)
    ) / (1 if o else 2)


def summarize(split):
    rows = load(split)
    ct = verify(rows, split)
    n = len(rows)
    means = {}
    pairs = {}
    for a in ex.ARMS:
        zs = [r["arms"][a] for r in rows]
        logs = [(ex.receipt(z) or {}).get("prefix125") or {} for z in zs]
        means[a] = dict(
            U=float(sum(utility(r, a) for r in rows) / n),
            root_rows=sum(z["rows"] for z in zs),
            visits=sum(z["it"] for z in zs),
            queries=sum(map(queries, zs)),
            root_cpu=sum(z["srv_cpu_ms"] + z["py_cpu_ms"] for z in zs),
            proof_ms=sum(
                p["elapsed_ns"] / 1e6
                for z in zs
                for p in (ex.decision(z) or {}).get("proofs", [])
            ),
            certified=sum(l.get("certified", False) for l in logs),
            early_purchases=sum(
                p["at"] < 16 for l in logs for p in l.get("purchases", [])
            ),
            checks=sum(l.get("checks", 0) for l in logs),
        )
    for a, b in (("E", "W"), ("F", "E"), ("F", "W"), ("H", "W"), ("F", "X")):
        ds = [utility(r, a) - utility(r, b) for r in rows]
        for r, d in zip(rows, ds):
            x, y = r["arms"][a], r["arms"][b]
            if x["best"] == y["best"]:
                assert d == PRICE * (y["rows"] - x["rows"]) + PROOF * (
                    queries(y) - queries(x)
                )
        rng = random.Random(12588)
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
        source_sha=sha(RUN / (split.upper() + "125.jsonl")),
        scope="actual reached roots, W/X continuations and exact prefix/proof parity; H uncertified",
    )
    write(D / ("SUMMARY_" + split.upper() + "125.json"), out)
    return out
