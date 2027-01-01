"""Independent graph closure, path obligations and warm proof replay."""

from collections import Counter
from functools import lru_cache
import copy, json, math
from pathlib import Path

_CAL = json.loads(
    (
        Path(__file__).resolve().parents[1]
        / "quartz_origin135_priced_metacontrol_20261203"
        / "CALIBRATION135.json"
    ).read_text()
)


def net135(v, at, need):
    p = _CAL["cells"][2 * int(at == 12) + int(need == 1)]["predicted"]
    c = _CAL["price"]
    return (
        p["epistemic" if v == "E" else "gain"]
        - c[0] * p["paid"]
        - c[1] * p["logical"]
        - c[2]
    )


def model_valid(v):
    return (
        len(v) == 5
        and v[0] == "M"
        and all(c in "0123" for c in v[1:])
        and (v[1:3] == "00" or v[3:] == "00")
    )


def is136(v):
    return v in (
        "F00",
        "F10",
        "F01",
        "F11",
        "R10",
        "R01",
        "L10",
        "L01",
        "K",
        "AK",
        "T137",
        "U137",
        "Q",
        "AQ",
        "Z138",
    ) or model_valid(v)


def action(v, at, need):
    if v in ("T137", "Z138"):
        return 3 * int(at == 4 and need == 1)
    if v == "U137":
        return 3 * int(at == 4)
    if model_valid(v):
        return int(v[1 + 2 * int(at == 12) + int(need == 1)])
    return {
        "F00": 0,
        "F10": int(at == 4),
        "F01": int(at == 12),
        "F11": 1,
        "K": 1,
        "AK": 1,
        "R10": 2 * int(at == 4),
        "R01": 2 * int(at == 12),
        "L10": 3 * int(at == 4),
        "L01": 3 * int(at == 12),
    }.get(v, 1)


def cap(v, at, need):
    return (0, 8, 16, 8)[action(v, at, need)]


def gate135(v, at, need):
    if is136(v):
        return cap(v, at, need) > 0
    return (
        False
        if v == "N"
        else net135(v, at, need) > 0
        if v in ("V", "AV", "E")
        else True
    )


def neg(v):
    return -v[1], -v[0]


def reg(bs):
    return min(
        max([0] + [y[1] - x[0] for j, y in enumerate(bs) if j != i])
        for i, x in enumerate(bs)
    )


def width(bs):
    return sum(u - l for l, u in bs)


def contains(r, k):
    return r[0] & k[0] == r[0] and r[1] & k[1] == r[1]


def ordered(k):
    return (k[1], k[0]) if k[2] >> 42 else (k[0], k[1])


def plan(g, root, start, emp):
    bs0 = g.bounds()
    bounds = [neg(bs0.get(c, (-1, 1))) for c in g.graph[root].values()]
    # Root graph insertion order is legal move order, not PUCT edge order.
    bs = [neg(bs0.get(g.graph[root][a["mv"]], (-1, 1))) for a in start]
    lo = max(v[0] for v in bs)
    base = reg(bs)
    pool = sorted(
        (i for i, (l, u) in enumerate(bs) if l != u and u >= lo and base > 0),
        key=lambda i: (emp[start[i]["mv"]][0], i),
        reverse=True,
    )[:2]
    inf = 1000000

    @lru_cache(None)
    def need(k, goal):
        l, u = bs0.get(k, (-1, 1))
        if not l <= goal <= u:
            return inf
        if l == u:
            return 0
        if k not in g.graph:
            return 1
        costs = [need(c, -goal) for c in g.graph[k].values()]
        return min(costs) if goal == 1 else min(inf, sum(costs))

    best = None
    for i in pool:
        k = g.graph[root][start[i]["mv"]]
        for goal in (-1, 1):
            n = need(k, goal)
            if not 0 < n < inf:
                continue
            after = bs.copy()
            after[i] = (-goal, -goal)
            gain = base - reg(after)
            if gain <= 0:
                continue
            if best and gain * (1 + best["need"]) <= best["headroom"] * (1 + n):
                continue
            path = [k]
            p = k
            gg = goal
            while p in g.graph:
                opts = [
                    (need(c, -gg), c)
                    for c in g.graph[p].values()
                    if 0 < need(c, -gg) < inf
                ]
                assert opts
                p = min(opts, key=lambda z: (z[0] if gg == 1 else -z[0], z[1]))[1]
                path.append(p)
                gg = -gg
            best = dict(root_index=i, root_goal=goal, need=n, headroom=gain, path=path)
    return bs, best


def seed(g, target):
    bs = g.bounds()
    out = {}
    keys = set(g.graph)
    for children in g.graph.values():
        keys.update(children.values())
    for k in keys:
        if not contains(target, k):
            continue
        b = bs.get(k, (-1, 1))
        tag = g.tags.get(k, 99)
        if b[0] == b[1]:
            item = (b[0], 2 if tag == b[0] else 3)
        elif tag is None:
            item = (None, 1)
        else:
            continue
        a = ordered(k)
        old = out.get(a)
        if old is None:
            out[a] = item
        elif old[0] is not None and item[0] is not None:
            assert old[0] == item[0]
            out[a] = (old[0], min(old[1], item[1]))
        elif item[0] is not None:
            out[a] = item
    return out


def replay136(g, root, start, emp, rec, mode, oracle, Obligation):
    bs, p = plan(g, root, start, emp)
    assert rec["mode"] == mode and rec["before"] == [list(v) for v in bs]
    policy = rec.get("policy135")
    variant = policy["variant"] if policy else ""
    probe_cap = 8
    if policy is not None:
        v = policy["variant"]
        at = rec["at"]
        assert policy["at"] == at
        diagnostic = v in ("F00", "F10", "F01", "F11", "R10", "R01", "L10", "L01")
        both = not diagnostic and not gate135(v, at, 1) and not gate135(v, at, 2)
        need = None if both or p is None else p["need"]
        reason = (
            "slot_gate"
            if both
            else "no_plan"
            if p is None
            else "admitted"
            if gate135(v, at, need)
            else "price_gate"
        )
        assert (
            policy["reason"] == reason
            and policy["need"] == need
            and policy["buy"] == (reason == "admitted")
        )
        if need is not None:
            assert policy["cell"] == 2 * int(at == 12) + int(need == 1)
            if is136(v):
                assert (
                    policy["net"] is None
                    and policy["cap136"] == cap(v, at, need)
                    and policy["action136"] == action(v, at, need)
                )
                probe_cap = cap(v, at, need)
            else:
                assert abs(policy["net"] - net135(v, at, need)) < 1e-12
            for k, x in p.items():
                assert rec[k] == ([list(y) for y in x] if k == "path" else x)
        else:
            assert policy["cell"] is None and policy["net"] is None
            if is136(v):
                assert policy["action136"] is None and policy["cap136"] is None
        assert isinstance(rec["planner_cpu135"], int) and rec["planner_cpu135"] >= 0
        if reason != "admitted":
            assert (
                rec["skipped"]
                and rec["logical"] == rec["paid"] == 0
                and rec["after"] == rec["before"]
            )
            return None, Counter(skipped133=1, declined135=int(reason != "no_plan"))
    if p is None:
        assert (
            rec["skipped"]
            and rec["logical"] == rec["paid"] == 0
            and rec["after"] == rec["before"]
        )
        return None, Counter(skipped133=1)
    assert not rec["skipped"]
    for k, v in p.items():
        assert rec[k] == ([list(x) for x in v] if k == "path" else v), (k, rec[k], v)
    target = p["path"][0]
    goal = p["root_goal"]
    leaf = p["path"][-1]
    effects = []
    pivot = False
    if (
        mode == 19 or (is136(variant) and action(variant, rec["at"], p["need"]) == 3)
    ) and leaf != target:
        l, u = g.bounds().get(leaf, (-1, 1))
        for v in range(l, u + 1):
            # Full graph closure independently, preserving all already known bounds.
            z = copy.deepcopy(g)
            z.values = g.bounds()
            z.values[leaf] = (v, v)
            try:
                b = z.bounds()
            except AssertionError:
                effects.append([v, None, None])
                continue
            after = [neg(b.get(g.graph[root][a["mv"]], (-1, 1))) for a in start]
            dw = width(bs) - width(after)
            dr = reg(bs) - reg(after)
            assert dw >= 0 and dr >= 0
            pivot |= dw > 0
            effects.append([v, dw, dr])
        if pivot:
            target = leaf
            goal *= (-1) ** (len(p["path"]) - 1)
    assert rec["pivot"] == pivot and rec["leaf_effects"] == effects
    assert rec["target"] == list(target) and rec["goal"] == goal
    seeds = {} if mode == 17 else seed(g, target)
    if rec.get("seed_band135") is not None:
        assert rec["seed_band135"] == 3
        seeds = {
            k: v
            for k, v in seeds.items()
            if (k[0] | k[1]).bit_count() <= (target[0] | target[1]).bit_count() + 3
        }
        assert rec["seed_count"] == len(seeds)
    elif "index_entries134" in rec:
        assert rec["seed_count"] is None and rec["index_entries134"] >= len(seeds)
    else:
        assert rec["seed_count"] == len(seeds)
    from delta112 import bits

    class Warm(Obligation):
        def __init__(self, a, b):
            super().__init__(a, b)
            self.seeds = seeds
            self.memo = {k: v for k, (v, _) in seeds.items()}
            self.kinds = []

        def query(self, t):
            assert not t.queried
            t.queried = True
            self.queries += 1
            k = (t.a, t.b)
            if k in self.seeds:
                v, kind = self.seeds[k]
            elif mode != 17 and k in self.memo:
                v = self.memo[k]
                kind = 4
            else:
                v = oracle(*k)
                kind = 0
                if mode != 17:
                    self.memo[k] = v
            self.kinds.append(kind)
            self.trace.append((t.a, t.b, t.d, v))
            if v is not None:
                t.l = t.u = v
                return
            if not t.d:
                return
            e = self.full ^ (t.a | t.b)
            opp = 0
            twos = []
            threes = []
            for w in self.W:
                z = w & e
                c = z.bit_count()
                if not w & t.a and c == 1:
                    opp |= z
                if not w & t.b:
                    assert c != 1
                    if c == 2:
                        twos.append(z)
                    if c == 3:
                        threes.append(z)
            assert opp.bit_count() <= 1
            if opp:
                self.skips += e.bit_count() - 1
            t.order = sorted(
                bits(opp or e),
                key=lambda m: (
                    -sum(bool(w & m) for w in twos),
                    -sum(bool(w & m) for w in threes),
                    m,
                ),
            )

    t = Warm(*ordered(target))
    l, u = t.run(goal, probe_cap)
    paid = t.kinds.count(0)
    assert (
        rec["result"] == [l, u]
        and rec["logical"] == t.queries <= probe_cap
        and rec["paid"] == paid
    )
    assert rec["trace"] == [list(v[:3]) for v in t.trace] and rec["kinds"] == t.kinds
    assert (
        rec["work"]["queries"] == t.queries
        and rec["work"]["cache_hits121"] == t.queries - paid
    )
    if mode != 17:
        assert rec["work"]["cache_misses121"] == paid
    old = g.bounds().get(target, (-1, 1))
    v = (max(l, old[0]), min(u, old[1]))
    assert v[0] <= v[1]
    g.values[target] = v
    b = g.bounds()
    after = [neg(b.get(g.graph[root][a["mv"]], (-1, 1))) for a in start]
    assert rec["after"] == [list(v) for v in after]
    assert rec["regret_gain"] == reg(bs) - reg(after) and rec["width_gain"] == width(
        bs
    ) - width(after)
    ct = Counter(
        jobs133=1,
        extra_queries=paid,
        logical133=t.queries,
        seed_miss_hits=t.kinds.count(1),
        seed_tag_hits=t.kinds.count(2),
        seed_derived_hits=t.kinds.count(3),
        local_memo_hits=t.kinds.count(4),
        pivotal_descent=int(pivot),
        graph_depth=len(p["path"]) - 1,
        regret_gain=rec["regret_gain"],
        width_gain=rec["width_gain"],
        exact133=int(v[0] == v[1]),
        planner_ns=rec["planner_ns"],
        probe_ns=rec["probe_ns"],
    )
    return target if v[0] == v[1] else None, ct


def feature(g, root, start, bs, p):
    target = p["path"][0]
    leaf = p["path"][-1]
    goal = p["root_goal"]
    effects = []
    pivot = False
    if leaf != target:
        l, u = g.bounds().get(leaf, (-1, 1))
        for v in range(l, u + 1):
            z = copy.deepcopy(g)
            z.values = g.bounds()
            z.values[leaf] = (v, v)
            try:
                b = z.bounds()
            except AssertionError:
                effects.append([v, None, None])
                continue
            after = [neg(b.get(g.graph[root][a["mv"]], (-1, 1))) for a in start]
            dw = width(bs) - width(after)
            dr = reg(bs) - reg(after)
            assert dw >= 0 and dr >= 0
            pivot |= dw > 0
            effects.append([v, dw, dr])
        if pivot:
            target = leaf
            goal *= (-1) ** (len(p["path"]) - 1)
    lo = max(l for l, u in bs)
    base = reg(bs)
    f = dict(
        need=p["need"],
        depth=len(p["path"]) - 1,
        goal=goal,
        pivot=pivot,
        goal_cert=pivot and any(v == goal and dr == base for v, dw, dr in effects),
        any_cert=pivot and any(dr == base for v, dw, dr in effects),
        eligible=sum(l != u and u >= lo and base > 0 for l, u in bs),
    )
    return f, effects, target, goal


def replay(g, root, start, emp, rec, mode, oracle, Obligation):
    policy = rec.get("policy135") or {}
    v = policy.get("variant", "")
    at = rec["at"]
    if v in ("T137", "U137", "Z138") and at == 4:
        bs, p = plan(g, root, start, emp)
        if p is not None and gate135(v, at, p["need"]):
            f, effects, target, goal = feature(g, root, start, bs, p)
            direct = (
                v == "Z138"
                and p["need"] == 1
                and len(p["path"]) == 1
                and p["headroom"] == reg(bs) > 0
            )
            if v == "Z138":
                f["direct138"] = direct
            assert (
                rec["feature137"] == f
                and rec["leaf_effects"] == effects
                and rec["pivot"] == f["pivot"]
                and rec["target"] == list(target)
                and rec["goal"] == goal
            )
            allowed = direct or (
                f["pivot"]
                and (
                    p["need"] == 1 and f["goal_cert"]
                    if v in ("T137", "Z138")
                    else f["any_cert"]
                )
            )
            if not allowed:
                assert (
                    rec["mode"] == mode
                    and rec["skipped"]
                    and rec["logical"] == rec["paid"] == 0
                    and rec["before"] == rec["after"] == [list(x) for x in bs]
                )
                for k, x in p.items():
                    assert rec[k] == ([list(y) for y in x] if k == "path" else x)
                assert (
                    policy["at"] == at
                    and policy["need"] == p["need"]
                    and policy["reason"] == "structural_gate"
                    and not policy["buy"]
                )
                assert (
                    policy["cell"] == int(p["need"] == 1)
                    and policy["cap136"] == 8
                    and policy["action136"] == 3
                    and policy["net"] is None
                )
                assert (
                    isinstance(rec["planner_cpu135"], int)
                    and rec["planner_cpu135"] >= 0
                )
                return None, Counter(skipped133=1, declined135=1)
            assert policy["reason"] == "admitted" and not rec["skipped"]
    return replay136(g, root, start, emp, rec, mode, oracle, Obligation)
