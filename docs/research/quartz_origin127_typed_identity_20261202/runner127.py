"""Paired actual native games; exact per-evaluator memory receipts."""

from checkpoint127 import *
import experiment127 as ex

sys.path.insert(0, str(P124))
import panel124 as ref
import base64, zlib, collections as C, time, random, statistics as st
from math127 import key, planes, unpack
from quartz.memory126 import Memo126
import numpy as np


def setup(model="X1"):
    import torch

    torch.set_num_threads(1)
    os.environ.update(
        QUARTZ_DISABLE_NN_CACHE="1",
        QUARTZ_NO_COMPILE="1",
        QUARTZ_DISABLE_ASYNC_PIPELINE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    p = read(D / "PLAN127.json")
    v = p["models"][model]
    assert sha(v["path"]) == v["sha256"]
    ex.b.RUST_BINARY = str(ex.NEW)
    ex.b.MODELS[model] = (v["path"], v["sha256"])


class Side127(ex.b.Side):
    def __init__(self, a, model):
        super().__init__(ex.SPECS[a], model)
        self.alias = a
        self.memo = Memo126(self.client.model, ex.b.MODELS[model][1], ex.MODES[a])
        self.client.model._quartz_memo126 = self.memo

    def reset(self):
        self.memo.verify_model()
        self.memo.reset_game()

    def step(self, b, pl, h):
        c = time.process_time()
        t = time.perf_counter()
        self.memo.begin(b, len(h))
        cpu = time.process_time() - c
        wall = time.perf_counter() - t
        meta = {"tt127": ex.TTMODES[self.alias]}
        if self.alias in ex.HISTORY:
            meta["moves126"] = h
        if self.alias == "Q":
            meta["canonical127"] = True
        z = self.move(b, pl, state_meta=meta)
        c = time.process_time()
        t = time.perf_counter()
        z["memo126"] = self.memo.end()
        z["py_cpu_ms"] += 1000 * (cpu + time.process_time() - c)
        z["wall_ms"] += 1000 * (wall + time.perf_counter() - t)
        assert not z.get("server_restart") and z["ec"] == len(z["memo126"]["events"])
        assert z["rows"] == sum(not e["hit"] for e in z["memo126"]["events"])
        return z


def raw(e):
    return zlib.decompress(base64.b64decode(e["input"]))


def output(e):
    return (e["policy"], e["value"], tuple(e["value_shape"]))


def bitset(a):
    return sum(1 << i for i, x in enumerate(a) if x)


def masks(x):
    assert x.shape == (17, 49) and np.all((x == 0) | (x == 1))
    assert np.all(x[16] == x[16, 0])
    a, b = bitset(x[0]), bitset(x[1])
    assert not a & b
    return (a, b) if x[16, 0] else (b, a)


def subset(r, k):
    return all(a & b == a for a, b in zip(r, k))


def query_board(x):
    return masks(x) + (int(x[16, 0]),)


def expected_root(h, a):
    e = planes(key(h, 0 if a in ex.HISTORY else len(h)))
    x = np.zeros((17, 49), dtype=np.float32)
    for j, m in enumerate(e[:16]):
        for k in range(49):
            x[j, k] = (m >> k) & 1
    x[16].fill(e[16])
    return x.tobytes()


def tensor_key(x):
    a, b = masks(x)
    h = int(x[16, 0] == 0) << 42
    for j in range(7):
        diff = np.logical_or(x[2 * j] != x[2 * j + 2], x[2 * j + 1] != x[2 * j + 3])
        ids = np.flatnonzero(diff)
        assert len(ids) <= 1
        if len(ids):
            h |= (int(ids[0]) + 1) << (6 * j)
    return (a, b, h)


def valid_key(k, root):
    a, b, c, r = unpack(k)
    assert a & b == 0 and a | b < 1 << 49 and c in (0, 1)
    assert len(set(r)) == len(r) and all(0 <= m < 49 and (a | b) & (1 << m) for m in r)
    assert subset(root, (a, b))
    assert (a.bit_count() - b.bit_count()) == c


def verify_tt(z, h, alias):
    t = (z.get("meta") or {}).get("tt127")
    events = z["memo126"]["events"]
    if t is None:
        assert (z.get("meta") or {}).get("acted") and not events
        return {}
    k = key(h, 0 if alias in ex.HISTORY else len(h))
    root = k[:2]
    assert t["mode"] == ex.TTMODES[alias] and tuple(t["root"]) == k
    assert t["lookups"] == t["bindings"] and t["unique_inputs"] >= t["unique_games"]
    assert t["bindings"] >= t["bound_nodes"] > 0 and t["lookups"] >= t["unique_inputs"]
    assert t["alias_bind"] == t["alias_bind_exact"] + t["alias_bind_unresolved"]
    assert t["alias_visit"] == t["alias_visit_exact"] + t["alias_visit_unresolved"]
    assert t["alias_visit_expanded"] <= t["alias_visit_unresolved"]
    if t["mode"] == 1:
        assert t["interned"] == 0
    if t["mode"] == 2:
        assert (
            t["interned"] == t["unique_inputs"]
            and t["alias_bind"] == t["alias_visit"] == 0
        )
    if t["mode"] == 3:
        assert (
            t["interned"] <= t["unique_inputs"]
            and t["alias_bind_unresolved"]
            == t["alias_visit_unresolved"]
            == t["game_collision_bind"]
            == 0
        )
    vs = set(map(tuple, t["visited_inputs"]))
    assert len(vs) == len(t["visited_inputs"]) and k in vs
    for v in vs:
        valid_key(v, root)
    for e in events:
        x = np.frombuffer(raw(e), dtype=np.float32).reshape(17, 49)
        v = tensor_key(x)
        assert v in vs, ("actual evaluator tensor key absent", v)
        assert planes(v)[:16] == tuple(bitset(p) for p in x[:16])
    for w in t["witnesses"]:
        a, b = tuple(w["first"]), tuple(w["observed"])
        assert a != b
        valid_key(a, root)
        valid_key(b, root)
        if t["mode"] == 3:
            assert (
                a[:2] == b[:2]
                and a[2] >> 42 == b[2] >> 42
                and w["terminal"] is not None
                and not w["expanded"]
            )
    return {
        "tt_searches": 1,
        "nn_key_checked": len(events),
        **{"tt_" + k: v for k, v in t.items() if type(v) == int and k != "mode"},
    }


def proofcount(z):
    return ref.queries(z)


def verify(g, a, b):
    h = list(g["opening"]["moves"])
    board = [0] * 49
    for i, m in enumerate(h):
        board[m] = 1 if i % 2 == 0 else -1
    stores = {s: C.OrderedDict() for s in "XY"}
    seen = {s: {} for s in "XY"}
    boardseen = {s: {} for s in "XY"}
    counts = {s: C.Counter() for s in "XY"}
    win = 0
    assert g["identity"]["X"] == g["identity"]["Y"]
    for i, z in enumerate(g["moves"]):
        pl = 1 if len(h) % 2 == 0 else -1
        side = "X" if (pl == 1) == g["x_black"] else "Y"
        alias = a if side == "X" else b
        assert side == z["side"] and z["alias"] == alias and not z.get("server_restart")
        assert z["rows"] >= 0 and z["ec"] >= z["rows"]
        r = z["memo126"]
        assert (
            r["mode"] == ex.MODES[alias]
            and r["turn"] == len(h)
            and r["capacity"] == 128
        )
        root = (bitset([x == 1 for x in board]), bitset([x == -1 for x in board]))
        assert tuple(r["root"]) == root
        st = stores[side]
        assert len(st) == r["before"]
        prev = len(st)
        if r["mode"] == 1:
            st.clear()
        if r["mode"] == 3:
            for k in list(st):
                if not subset(root, st[k][2]):
                    del st[k]
        assert r["pruned"] == prev - len(st)
        peak = len(st)
        ev = hits = 0
        ct = counts[side]
        if r["events"]:
            assert raw(r["events"][0]) == expected_root(h, alias), (
                "actual root history mismatch"
            )
            ct["root_input_checked"] += 1
        for j, e in enumerate(r["events"]):
            k = raw(e)
            x = np.frombuffer(k, dtype=np.float32).reshape(17, 49)
            m = masks(x)
            y = output(e)
            assert tuple(e["masks"]) == m and subset(root, m)
            p = np.frombuffer(base64.b64decode(e["policy"]), dtype=np.float32)
            v = np.frombuffer(base64.b64decode(e["value"]), dtype=np.float32)
            assert (
                p.size == 49
                and v.size == 1
                and np.all(np.isfinite(p))
                and np.all(np.isfinite(v))
            )
            assert abs(float(p.sum()) - 1) < 1e-5 and np.all(p >= 0)
            prior = seen[side].get(k)
            bk = query_board(x)
            bs = boardseen[side].setdefault(bk, {})
            if prior is not None:
                assert prior[0] == y
                ct["unlimited_repeat"] += 1
                ct["unlimited_cross_turn"] += prior[1] < len(h)
            if any(t < len(h) for t, _ in bs.values()):
                ct["board_cross_turn"] += 1
                if not prior or prior[1] == len(h):
                    ct["board_only_false_key"] += 1
                if any(t < len(h) and y != yp for t, yp in bs.values()):
                    ct["board_cross_turn_output_difference"] += 1
            if k in st:
                yy, origin, mm = st[k]
                assert e["hit"] and y == yy and tuple(e["origin"]) == origin and mm == m
                st.move_to_end(k)
                hits += 1
                ct["cross_turn_hit"] += origin[0] < len(h)
            else:
                assert not e["hit"] and tuple(e["origin"]) == (len(h), j)
                if r["mode"]:
                    st[k] = (y, (len(h), j), m)
                    if len(st) > r["capacity"]:
                        st.popitem(last=False)
                        ev += 1
            if prior is None:
                seen[side][k] = (y, len(h))
            bs.setdefault(k, (len(h), y))
            peak = max(peak, len(st))
        assert (len(st), ev, peak) == (r["size"], r["evicted"], r["peak"])
        assert z["ec"] == len(r["events"]) == z["rows"] + hits
        # Baseline logical request receipts are invariant under memoization.
        if alias not in "AGV":
            rec = dict(z, rows=z["ec"])
            sys.path.insert(0, str(P125))
            import experiment125 as old

            old.audit(rec, "X" if alias == "X" else "W")
            ref.features(rec, board, pl, "X" if alias == "X" else "W")
        ct.update(verify_tt(z, h, alias))
        ct.update(
            moves=1,
            logical=z["ec"],
            physical=z["rows"],
            hits=hits,
            visits=z["it"],
            proof=proofcount(z),
            pruned=r["pruned"],
            evicted=r["evicted"],
            cpu_ms=z["srv_cpu_ms"] + z["py_cpu_ms"],
            wall_ms=z["wall_ms"],
            prune_ns=r["prune_ns"],
            hit_moves=int(hits > 0),
        )
        ct["peak_entries"] = max(ct["peak_entries"], peak)
        mv = z["best"]
        assert 0 <= mv < 49 and not board[mv] and not win
        board[mv] = pl
        h.append(mv)
        if ex.b.winner_after(board, mv, pl):
            win = pl
            assert i == len(g["moves"]) - 1
    assert win or all(board)
    assert g["x_score"] == (0.5 if not win else float((win == 1) == g["x_black"]))
    return counts


def game(sides, opening, x_black):
    for s in sides.values():
        s.reset()
    h = opening["moves"].copy()
    board = np.zeros(49, dtype=np.int8)
    for i, m in enumerate(h):
        board[m] = 1 if i % 2 == 0 else -1
    moves = []
    win = 0
    while len(h) < 49:
        pl = 1 if len(h) % 2 == 0 else -1
        side = "X" if (pl == 1) == x_black else "Y"
        s = sides[side]
        z = s.step(board, pl, h)
        z["side"] = side
        z["alias"] = s.alias
        mv = z["best"]
        assert 0 <= mv < 49 and board[mv] == 0
        board[mv] = pl
        h.append(mv)
        moves.append(z)
        if ex.b.winner_after(board, mv, pl):
            win = pl
            break
    for s in sides.values():
        s.memo.verify_model()
    return dict(
        opening=opening,
        x_black=x_black,
        x_score=0.5 if not win else float((win == 1) == x_black),
        identity={s: x.memo.identity for s, x in sides.items()},
        manifests={s: x.manifest_hash for s, x in sides.items()},
        moves=moves,
    )


def compare(g, h):
    # Nonaliases: no forced parity; compare only common state prefix.
    n = eq = inputs = 0
    full = True
    for a, b in zip(g["moves"], h["moves"]):
        assert a["side"] != b["side"]
        n += 1
        same = all(a[k] == b[k] for k in ("best", "it", "ec", "v", "stop"))
        same_input = [(raw(x), output(x)) for x in a["memo126"]["events"]] == [
            (raw(x), output(x)) for x in b["memo126"]["events"]
        ]
        eq += same
        inputs += same_input
        if not (same and same_input):
            full = False
        if a["best"] != b["best"]:
            break
    full = full and n == len(g["moves"]) == len(h["moves"])
    return dict(
        common_roots=n,
        equal_search=eq,
        equal_eval_sequence=inputs,
        identical_path=int(full),
    )


def summarize(split, model="X1"):
    p = read(D / "PLAN127.json")
    panel = p["panels"][split]
    out = {}
    ids = {x["opening_id"]: x for x in read(panel["path"])["openings"]}
    for a, b in p[split]:
        f = RUN / split / (model + "_" + a + "__" + b + ".jsonl")
        rows = [json.loads(l) for l in f.open()]
        assert len(rows) == 2 * len(ids) and {
            (r["opening"]["opening_id"], r["x_black"]) for r in rows
        } == {(i, c) for i in ids for c in (True, False)}
        totals = {s: C.Counter() for s in "XY"}
        groups = C.defaultdict(dict)
        par = C.Counter()
        for g in rows:
            assert g["opening"] == ids[g["opening"]["opening_id"]]
            c = verify(g, a, b)
            for s in c:
                peak = max(totals[s]["peak_entries"], c[s]["peak_entries"])
                totals[s].update(c[s])
                totals[s]["peak_entries"] = peak
            groups[g["opening"]["opening_id"]][g["x_black"]] = g
        for g in groups.values():
            par.update(compare(g[True], g[False]))
        x, y = totals.values()
        ratio = lambda k: (x[k] / x["moves"]) / (y[k] / y["moves"]) if y[k] else None
        score = sum(g["x_score"] for g in rows) / len(rows)
        out[a + "__" + b] = dict(
            games=len(rows),
            score=score,
            physical_ratio=ratio("physical"),
            logical_ratio=ratio("logical"),
            cpu_ratio=ratio("cpu_ms"),
            wall_ratio=ratio("wall_ms"),
            matched=dict(par),
            counts={s: dict(c) for s, c in totals.items()},
            sha=sha(f),
            scope="same-model paired actual games; nonalias unless observed; no NI",
        )
    write(D / ("SUMMARY_" + split.upper() + "_" + model + "127.json"), out)
    return out


def run(split, model="X1"):
    setup(model)
    p = read(D / "PLAN127.json")
    panel = p["panels"][split]
    assert sha(panel["path"]) == panel["sha256"]
    for a, b in p[split]:
        f = RUN / split / (model + "_" + a + "__" + b + ".jsonl")
        f.parent.mkdir(exist_ok=True)
        assert not f.exists()
        sides = {"X": Side127(a, model), "Y": Side127(b, model)}
        try:
            with f.open("w") as o:
                for op in read(panel["path"])["openings"]:
                    games = []
                    for color in (True, False):
                        g = game(sides, op, color)
                        verify(g, a, b)
                        games.append(g)
                        o.write(json.dumps(g, separators=(",", ":")) + "\n")
                        o.flush()
                    compare(*games)
        finally:
            for s in sides.values():
                s.close()
        print(
            "GAMES127",
            split,
            model,
            a,
            b,
            len(read(panel["path"])["openings"]) * 2,
            flush=True,
        )
    return summarize(split, model)


if __name__ == "__main__":
    print(json.dumps(run(*sys.argv[1:])), flush=True)
