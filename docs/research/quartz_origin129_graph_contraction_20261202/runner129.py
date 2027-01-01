"""Actual serial resident games and independent full-path/NN/proof audit."""

from checkpoint129 import *
import experiment129 as ex
import numpy as np, collections as C, base64, zlib, time
from quartz.memory126 import Memo126

sys.path.insert(0, str(P128))
from math128 import credits
from math120 import Obligation, INF, recommendation


def raw(e):
    return zlib.decompress(base64.b64decode(e["input"]))


def out(e):
    return e["policy"], e["value"], tuple(e["value_shape"])


def tensor(h):
    e = ex.planes(ex.exact_key(h))
    x = np.zeros((17, 49), np.float32)
    for j, m in enumerate(e[:16]):
        for k in range(49):
            x[j, k] = (m >> k) & 1
    x[16].fill(e[16])
    return x.tobytes()


def board(h):
    b = np.zeros(49, dtype=np.int8)
    for i, m in enumerate(h):
        assert b[m] == 0
        b[m] = 1 if i % 2 == 0 else -1
    return b


def bits(x):
    return sum(1 << i for i, v in enumerate(x) if v)


def get(z):
    return z["meta"]["resident128"]


class Side(ex.b.Side):
    def __init__(self, a, model):
        super().__init__("W124_t1@32", model)
        self.a = a
        self.first = True
        self.audit = True
        self.legacy = False
        self.memo = Memo126(
            self.client.model, ex.b.MODELS[model][1], 3 if a in ex.CACHE else 0
        )
        self.client.model._quartz_memo126 = self.memo

    def reset(self):
        self.memo.verify_model()
        self.memo.reset_game()
        self.first = True

    def step(self, h):
        b = board(h)
        pl = 1 if len(h) % 2 == 0 else -1
        c = time.process_time()
        t = time.perf_counter()
        self.memo.begin(b, len(h))
        cpu = time.process_time() - c
        wall = time.perf_counter() - t
        meta = dict(
            moves126=h,
            tt127=2,
            resident128=ex.MODES[self.a],
            reset128=self.first,
            budget128=ex.BUDGET,
            model128=self.memo.identity["checkpoint_sha"],
        )
        if not self.legacy:
            meta.update(contraction129=ex.CONTRACT[self.a], audit129=self.audit)
        z = self.move(b, pl, state_meta=meta)
        self.first = False
        c = time.process_time()
        t = time.perf_counter()
        z["memo126"] = self.memo.end()
        z["py_cpu_ms"] += 1000 * (cpu + time.process_time() - c)
        z["wall_ms"] += 1000 * (wall + time.perf_counter() - t)
        z["alias"] = self.a
        assert not z.get("server_restart") and z["ec"] == len(z["memo126"]["events"])
        assert z["rows"] == sum(not e["hit"] for e in z["memo126"]["events"])
        return z


def proof_replay(h, r):
    a, b, c, _ = ex.unpack(ex.exact_key(h))
    if c:
        a, b = b, a
    arms = [dict(v) for v in r["end"]]
    d = r["proof"]
    nq = 0
    nc = 0
    if d is not None:
        assert d["base"]["at"] == r["end_n"] and d["base"]["legal"] == len(arms)
        for x, y in zip(arms, d["base"]["arms"]):
            for k in ("n", "w", "exact", "prior"):
                assert x[k] == y[k]
        cand = sorted(
            (i for i, x in enumerate(arms) if x["exact"] is None),
            key=lambda i: (arms[i]["n"], i),
            reverse=True,
        )[:2]
        assert cand == d["candidates"]
        j = 0
        ordinal = 0
        for p in d["proofs"]:
            assert j < len(cand) and p["index"] == cand[j]
            i = cand[j]
            m = arms[i]["mv"]
            assert p["move_idx"] == m
            g = 1 if j == 0 else -1
            t = Obligation(b, a | (1 << m))
            ss = []
            for quantum in (16, 48):
                wb = t.pair()
                need = wb[int(g == -1)]
                if need == 0 or need >= INF:
                    break
                before = t.queries
                l, u = t.run(g, quantum)
                paid = t.queries - before
                ss.append(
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
                p["trace120"] == [list(x[:3]) for x in t.trace] and p["slices119"] == ss
            )
            assert (
                p["value"] == v
                and p["interval119"] == [-u, -l]
                and p["work"]["queries"] == t.queries
            )
            nq += t.queries
            nc += v is not None
            if v is not None:
                arms[i]["exact"] = v
            j += 1
        assert j == len(cand) or any(x["exact"] == 1 for x in arms)
    i = recommendation(arms)
    assert r["recommended_idx"] == i and r["best"] == arms[i]["mv"]
    return nq, nc


def verify(z, h, store, prior):
    r = get(z)
    a = z["alias"]
    b = ex.BUDGET
    k = ex.exact_key(h)
    root = k[:2]
    memo = z["memo126"]
    assert r["key"] == list(k) and r["mode"] == ex.MODES[a] and r["budget"] == b
    assert (
        memo["turn"] == len(h)
        and tuple(memo["root"]) == root
        and memo["mode"] == (3 if a in ex.CACHE else 0)
    )
    assert not z.get("server_restart") and 0 <= z["rows"] <= z["ec"] <= b + 1
    assert z["it"] == r["additional"] and z["ec"] == r["calls"] == len(memo["events"])
    expected = []
    ct = C.Counter(
        moves=1,
        logical=z["ec"],
        physical=z["rows"],
        visits=z["it"],
        cpu_ms=z["py_cpu_ms"] + z["srv_cpu_ms"],
        wall_ms=z["wall_ms"],
    )
    if r["certificate"]:
        assert (
            r["calls"] == r["additional"] == 0
            and not r["retained"]
            and z["meta"]["acted"]
        )
        ct["root_cert"] = 1
        next_prior = None
    else:
        assert not z["meta"]["acted"] and r["tt_alias_bind"] == r["tt_alias_visit"] == 0
        assert 0 <= r["matched"] <= r["attempted"]
        if r["previous_len"] is not None:
            assert (
                prior is not None
                and r["previous_len"] == len(prior)
                and h[: len(prior)] == prior
            )
            assert r["attempted"] == len(h) - len(prior)
            ct["promotion_attempts"] += 1
        else:
            assert prior is None or ex.MODES[a] == 0
        if r["retained"]:
            assert r["attempted"] == r["matched"] > 0
            assert r["root_calls"] == int(not r["was_expanded"])
            ct["retained"] += 1
            ct["retained_expanded"] += r["was_expanded"]
        else:
            assert r["old_n"] == 0 and r["root_calls"] == 1
        ct["inherited_visits"] += r["old_n"]
        ct["root_calls"] += r["root_calls"]
        ct["reset"] += r["reset"]
        ct["reset_nodes"] += r["reset_nodes"]
        ct["reset_edges"] += r["reset_edges"]
        ct["reset_visits"] += r["reset_visits"]
        old, start, end = r["inherited"], r["start"], r["end"]
        assert len(old) == len(start) == len(end) == 49 - len(h)
        for xs, n in ((old, r["old_n"]), (start, r["start_n"]), (end, r["end_n"])):
            assert sum(v["n"] for v in xs) == n and {v["mv"] for v in xs} == set(
                np.flatnonzero(board(h) == 0)
            )
            assert all(abs(v["w"]) <= v["n"] + 1e-7 for v in xs)
        ns = [v["n"] for v in old]
        eligible = [i for i, v in enumerate(old) if v["exact"] != -1]
        reset, f, d = credits(ns, eligible, b, ex.MODES[a])
        reset = reset or a == "C"
        assert (r["reset"], r["planned"], r["gap_required"]) == (
            reset,
            b if reset else f,
            d,
        )
        assert r["additional"] <= r["planned"]
        assert r["end_n"] == r["start_n"] + r["additional"]
        for x, y in zip(old, start):
            assert all(x[j] == y[j] for j in ("mv", "prior", "exact"))
            if reset:
                assert y["n"] == 0 and y["w"] == 0
            else:
                assert x == y
        cur = {v["mv"]: dict(v) for v in start}
        if r["root_calls"]:
            expected.append(tensor(h))
        for s in r["steps"]:
            path = s["path"]
            assert path and len(set(h + path)) == len(h + path)
            assert s["leaf_key"] == list(ex.exact_key(h + path))
            v = cur[path[0]]
            assert (
                v["n"] == s["n_before"]
                and v["w"] == s["w_before"]
                and s["n_after"] == s["n_before"] + 1
            )
            reward = (-1) ** len(path) * s["leaf_value"]
            assert (
                abs(s["w_after"] - s["w_before"] - reward) < 1e-7
                and abs(s["leaf_value"]) <= 1 + 1e-7
            )
            v["n"] = s["n_after"]
            v["w"] = s["w_after"]
            if s["nn"]:
                assert s["nn"] == 1
                expected.append(tensor(h + path))
            ct["path_nodes"] += len(path)
            ct["free"] += 1 - s["nn"]
        assert len(r["steps"]) == r["additional"] and list(cur.values()) == end
        assert len(expected) == r["calls"] and r["loop_calls"] == sum(
            s["nn"] for s in r["steps"]
        )
        q, cert = proof_replay(h, r)
        ct["proof_queries"] += q
        ct["proof_certificates"] += cert
        c = r["contraction129"]
        mode = ex.CONTRACT[a]
        assert c["mode"] == mode
        assert c["walks"] == (len(r["steps"]) - c["contracted"] if mode else 0)
        assert c["replayed_board_actions"] == (
            sum(len(s["path"]) for s in r["steps"] if s["nn"]) if mode else 0
        )
        assert c["avoided_board_actions"] == (
            sum(len(s["path"]) * (2 - s["nn"]) for s in r["steps"]) if mode else 0
        )
        assert c["contracted"] == sum(t["k"] for t in c["blocks"])
        assert c["checks"] >= len(c["blocks"]) and (
            mode == 2 or not c["blocks"] and not c["checks"]
        )
        prev_end = 0
        for t in c["blocks"]:
            i, k = t["at"], t["k"]
            assert (
                2 <= k <= 16 and i >= 2 and i >= prev_end and i + k <= len(r["steps"])
            )
            prev_end = i + k
            for step in r["steps"][i - 2 : i + k]:
                assert (
                    step["nn"] == 0
                    and step["path"] == t["path"]
                    and step["leaf_key"] == t["leaf_key"]
                    and step["leaf_value"] == t["value"]
                )
        if c["digest"] is not None:
            assert len(c["digest"]["hash"]) == 16 and c["digest"]["nodes"] > 0
            ct["digest_checks"] += 1
        ct.update(
            graph_walks=c["walks"],
            avoided=c["avoided_board_actions"],
            replayed=c["replayed_board_actions"],
            contracted=c["contracted"],
            block_checks=c["checks"],
            blocks=len(c["blocks"]),
            loop_ns=c["loop_ns"],
        )
        assert r["best"] == z["best"]
        ct["planned"] += r["planned"]
        ct["credit"] += b - r["planned"]
        next_prior = h.copy() if ex.MODES[a] != 0 else None
    assert [raw(e) for e in memo["events"]] == expected
    # Recompute exact LRU state from full input bytes; every hit must match
    # the returned original output and the current monotone game root.
    before = len(store)
    assert memo["before"] == before
    if a in ex.CACHE:
        for x in list(store):
            m = store[x][2]
            if not all(u & v == u for u, v in zip(root, m)):
                del store[x]
    assert memo["pruned"] == before - len(store)
    ev = hits = 0
    peak = len(store)
    for j, e in enumerate(memo["events"]):
        x = raw(e)
        m = tuple(e["masks"])
        v = out(e)
        assert all(u & w == u for u, w in zip(root, m))
        if x in store:
            y, org, mm = store[x]
            assert e["hit"] and v == y and tuple(e["origin"]) == org and mm == m
            store.move_to_end(x)
            hits += 1
        else:
            assert not e["hit"] and tuple(e["origin"]) == (len(h), j)
            if a in ex.CACHE:
                store[x] = (v, (len(h), j), m)
                if len(store) > 128:
                    store.popitem(last=False)
                    ev += 1
        peak = max(peak, len(store))
    assert (len(store), ev, peak) == (memo["size"], memo["evicted"], memo["peak"])
    assert z["rows"] + hits == z["ec"]
    ct["hits"] += hits
    assert board(h)[z["best"]] == 0
    return ct, next_prior


def play(sides, op, x_black):
    for s in sides.values():
        s.reset()
    h = op["moves"].copy()
    zs = []
    win = 0
    while len(h) < 49:
        pl = 1 if len(h) % 2 == 0 else -1
        side = "X" if (pl == 1) == x_black else "Y"
        z = sides[side].step(h)
        z["side"] = side
        h.append(z["best"])
        zs.append(z)
        if ex.b.winner_after(board(h), z["best"], pl):
            win = pl
            break
    for s in sides.values():
        s.memo.verify_model()
    return dict(
        opening=op,
        x_black=x_black,
        x_score=0.5 if not win else float((win == 1) == x_black),
        moves=zs,
        identity={k: s.memo.identity for k, s in sides.items()},
    )


def verify_game(g, a, b):
    h = g["opening"]["moves"].copy()
    st = {s: C.OrderedDict() for s in "XY"}
    pr = dict(X=None, Y=None)
    cs = {s: C.Counter() for s in "XY"}
    win = 0
    assert g["identity"]["X"] == g["identity"]["Y"]
    for i, z in enumerate(g["moves"]):
        pl = 1 if len(h) % 2 == 0 else -1
        side = "X" if (pl == 1) == g["x_black"] else "Y"
        assert z["side"] == side and z["alias"] == (a if side == "X" else b)
        c, pr[side] = verify(z, h, st[side], pr[side])
        cs[side].update(c)
        h.append(z["best"])
        if ex.b.winner_after(board(h), z["best"], pl):
            win = pl
            assert i == len(g["moves"]) - 1
    assert win or len(h) == 49
    assert g["x_score"] == (0.5 if not win else float((win == 1) == g["x_black"]))
    return cs


def sem(z):
    r = get(z).copy()
    r.pop("contraction129", None)
    if r.get("proof"):
        p = r["proof"].copy()
        p["proofs"] = [
            {k: v for k, v in x.items() if k != "elapsed_ns"} for x in p["proofs"]
        ]
        r["proof"] = p
    return r


def equal(z, y, require_digest=True):
    assert sem(z) == sem(y), "semantic receipt mismatch"
    assert [(raw(e), out(e)) for e in z["memo126"]["events"]] == [
        (raw(e), out(e)) for e in y["memo126"]["events"]
    ]
    a, b = get(z), get(y)
    if not a["certificate"] and require_digest:
        assert (
            a["contraction129"]["digest"] is not None
            and a["contraction129"]["digest"] == b["contraction129"]["digest"]
        ), "full graph fingerprint mismatch"
    for k in ("best", "ec", "it", "v", "stop"):
        assert z[k] == y[k], k


def pair(g, h, a, b):
    assert g["x_score"] == 1 - h["x_score"] and len(g["moves"]) == len(h["moves"])
    n = 0
    for z, y in zip(g["moves"], h["moves"]):
        assert z["side"] != y["side"]
        equal(z, y)
        if (a in ex.CACHE) == (b in ex.CACHE):
            assert z["rows"] == y["rows"]
        n += 1
    return dict(common=n, equal=n, identical=1)


def summarize(split, model="X1"):
    p = read(D / "PLAN129.json")
    ops = read(p["panels"][split]["path"])["openings"]
    ids = {x["opening_id"]: x for x in ops}
    ret = {}
    for a, b in p[split]:
        f = RUN / split / (model + "_" + a + "__" + b + ".jsonl")
        gs = [json.loads(l) for l in f.open()]
        assert len(gs) == 2 * len(ids) and {
            (g["opening"]["opening_id"], g["x_black"]) for g in gs
        } == {(i, c) for i in ids for c in (True, False)}
        cs = {s: C.Counter() for s in "XY"}
        groups = C.defaultdict(dict)
        same = C.Counter()
        for g in gs:
            assert g["opening"] == ids[g["opening"]["opening_id"]]
            c = verify_game(g, a, b)
            for s in c:
                cs[s].update(c[s])
            groups[g["opening"]["opening_id"]][g["x_black"]] = g
        for g in groups.values():
            same.update(pair(g[True], g[False], a, b))
        x, y = cs.values()
        ratio = lambda k: (x[k] / x["moves"]) / (y[k] / y["moves"]) if y[k] else None
        ret[a + "__" + b] = dict(
            games=len(gs),
            score=sum(g["x_score"] for g in gs) / len(gs),
            physical_ratio=ratio("physical"),
            logical_ratio=ratio("logical"),
            cpu_ratio=ratio("cpu_ms"),
            wall_ratio=ratio("wall_ms"),
            matched=dict(same),
            counts={s: dict(c) for s, c in cs.items()},
            sha=sha(f),
        )
    write(D / ("SUMMARY_" + split.upper() + "_" + model + "129.json"), ret)
    return ret


def run(split, model="X1"):
    ex.setup(model)
    p = read(D / "PLAN129.json")
    v = p["panels"][split]
    assert sha(v["path"]) == v["sha256"]
    for a, b in p[split]:
        f = RUN / split / (model + "_" + a + "__" + b + ".jsonl")
        f.parent.mkdir(exist_ok=True)
        assert not f.exists()
        sides = {"X": Side(a, model), "Y": Side(b, model)}
        try:
            with f.open("w") as o:
                for op in read(v["path"])["openings"]:
                    gs = []
                    for c in (True, False):
                        g = play(sides, op, c)
                        verify_game(g, a, b)
                        gs.append(g)
                        o.write(json.dumps(g, separators=(",", ":")) + "\n")
                        o.flush()
                    pair(*gs, a, b)
        finally:
            for s in sides.values():
                s.close()
        print("GAMES129", split, model, a, b, 2 * v["n"], flush=True)
    return summarize(split, model)


if __name__ == "__main__":
    print(json.dumps(run(*sys.argv[1:])), flush=True)
