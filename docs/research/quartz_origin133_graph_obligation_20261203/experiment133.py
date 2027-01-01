from checkpoint133 import *
import random, collections as C, math, time
import numpy as np

sys.path.insert(0, str(ROOT / "scripts/p2"))
sys.path.insert(0, str(ROOT / "docs/research/quartz_origin127_typed_identity_20261202"))
import p2bench as b
from math127 import key as exact_key

sys.path.insert(0, str(ROOT / "docs/research/quartz_origin112_incremental_20261202"))
from delta112 import dec, terminal as bit_terminal
from functools import lru_cache

sys.path.insert(0, str(ROOT / "docs/research/quartz_origin120_obligation_20261202"))
from math120 import Obligation, INF

sys.path.insert(
    0, str(ROOT / "docs/research/quartz_origin132_metacognition_mutation_20261203")
)
import panel132 as pm
import reference133 as ref133
import copy


def regret_bound(a, i):
    return max([0] + [u - a[i][0] for j, (l, u) in enumerate(a) if j != i])


def robust_bound(a):
    return min(regret_bound(a, i) for i in range(len(a)))


def rulekey(k):
    return k[0], k[1], k[2] >> 42


plan = read(D / "PLAN133.json")
os.environ.update(
    QUARTZ_DISABLE_NN_CACHE="1",
    QUARTZ_NO_COMPILE="1",
    QUARTZ_DISABLE_ASYNC_PIPELINE="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
b.RUST_BINARY = os.environ.get("QUARTZ133_BINARY", str(RUN / "mcts_demo133"))
PANEL = read(
    ROOT
    / "docs/research/quartz_origin132_metacognition_mutation_20261203/PANEL132.json"
)["rows"]
b.MODELS["X1"] = (plan["model"], plan["model_sha"])
assert sha(plan["model"]) == plan["model_sha"]
UNKNOWN = (-1, 1)


def key(h):
    return tuple(exact_key(h))


def board(h):
    x = np.zeros(49, np.int8)
    for j, m in enumerate(h):
        assert x[m] == 0
        x[m] = 1 if j % 2 == 0 else -1
    return x


def terminal(h):
    if h:
        x = board(h)
        if b.winner_after(x, h[-1], int(x[h[-1]])):
            return -1
        if len(h) == 49:
            return 0
    return None


@lru_cache(maxsize=250000)
def oracle(a, b):
    v = bit_terminal(a, b, 7, 4)
    return v if v is not None else dec(a, b, cap=49)[0]


def tag(h):
    a, b, k = key(h)
    return oracle(b, a) if k >> 42 else oracle(a, b)


def neg(v):
    return -v[1], -v[0]


class IndependentGraph:
    def __init__(self, h):
        self.graph = {}
        self.values = {}
        self.tags = {}
        self.add(h)

    def add(self, h):
        k = key(h)
        assert k not in self.graph and terminal(h) is None
        children = {}
        for m in range(49):
            if m in h:
                continue
            c = h + [m]
            v = tag(c)
            ck = key(c)
            children[m] = ck
            if ck in self.tags:
                assert self.tags[ck] == v
            self.tags[ck] = v
            if v is not None:
                if ck in self.values:
                    assert self.values[ck][0] <= v <= self.values[ck][1]
                self.values[ck] = (v, v)
        self.graph[k] = children

    def bounds(self):
        out = self.values.copy()
        for k in sorted(
            self.graph, key=lambda k: (k[0] | k[1]).bit_count(), reverse=True
        ):
            vals = [neg(out.get(c, UNKNOWN)) for c in self.graph[k].values()]
            old = out.get(k, UNKNOWN)
            out[k] = (
                max(old[0], max(x[0] for x in vals)),
                min(old[1], max(x[1] for x in vals)),
            )
            assert out[k][0] <= out[k][1]
        return out


def trans(m, g):
    x, y = divmod(m, 7)
    if g >= 4:
        y = 6 - y
    for _ in range(g % 4):
        x, y = y, 6 - x
    return 7 * x + y


def orbit(k):
    a, b, c = rulekey(k)

    def mask(x, g):
        return sum(1 << trans(m, g) for m in range(49) if x >> m & 1)

    return {(mask(a, g), mask(b, g), c) for g in range(8)}


@lru_cache(maxsize=100000)
def canon(k):
    return min(orbit(k))


def verify(h, z, arm, budget, memory):
    r = z["meta"]["resident128"]
    mode = plan["arms"][arm]
    assert (
        not z.get("server_restart") and z["rows"] == z["ec"] == r["calls"] <= budget + 1
    )
    assert r["key"] == list(key(h))
    assert z["best"] not in h and 0 <= z["best"] < 49
    ct = C.Counter(
        moves=1,
        physical=z["rows"],
        visits=z["it"],
        cpu_ms=z["srv_cpu_ms"] + z["py_cpu_ms"],
        wall_ms=z["wall_ms"],
    )
    if r["certificate"]:
        assert r["calls"] == r["additional"] == 0
        ct["root_cert"] = 1
        return ct
    p = r["proof130"]
    assert p["mode"] == mode and r["root_calls"] == 1
    symmetric = 10 <= mode <= 14 or mode == 16
    rk = canon if symmetric else rulekey
    assert (
        p["decision_policy"] == [[z["best"], 1.0]]
        and p["policy_kind"] == "empirical_visits_not_decision"
    )
    assert (
        r["start_n"] == 0
        and r["end_n"] == r["additional"] == len(r["steps"]) == z["it"] <= 4 * budget
    )
    assert (
        r["loop_calls"] == sum(s["nn"] for s in r["steps"]) == r["calls"] - 1 <= budget
    )
    assert r["best"] == z["best"]
    assert r["tt_alias_bind"] == r["tt_alias_visit"] == 0
    start = r["start"]
    end = r["end"]
    assert {a["mv"] for a in start} == set(range(49)) - set(h)
    empirical = {a["mv"]: [0, 0.0] for a in start}
    g = IndependentGraph(h)
    m = r.get("proof131")
    assert (m is not None) == (mode >= 6)
    p133 = r.get("proof133")
    assert (p133 is not None) == (mode >= 15)
    new_probes = {}
    used133 = set()
    if p133 is not None:
        pp = p133["prune"]
        assert pp["before"] == len(memory)
        alias_count = lambda: (
            len(set().union(*(orbit(tuple(c["key"])) for c in memory.values())))
            if symmetric
            else 0
        )
        assert pp["aliases_before"] == alias_count()
        gone = []
        for k, c in list(memory.items()):
            ks = orbit(tuple(c["key"])) if symmetric else [rulekey(tuple(c["key"]))]
            if not any(ref133.contains(key(h), x) for x in ks):
                gone.append(c)
                del memory[k]
        assert sorted(gone, key=lambda c: c["key"]) == pp["removed"]
        assert len(memory) == pp["after"] and pp["aliases_after"] == alias_count()
        ct["prune_calls"] += 1
        ct["prune_removed"] += len(gone)
        ct["memory_pre"] += pp["before"]
        ct["memory_post"] += pp["after"]
        ct["alias_removed"] += pp["aliases_before"] - pp["aliases_after"]
        for q in p133["acquisitions"]:
            assert q["at"] in (4, 12) and q["at"] not in new_probes and mode >= 17
            new_probes[q["at"]] = q
        assert sum(q["paid"] for q in new_probes.values()) == p133["paid"]
        assert sum(q["logical"] for q in new_probes.values()) == p133["logical"] <= 16

    def replay133(at):
        if at not in new_probes or at in used133:
            return
        used133.add(at)
        q = new_probes[at]
        if mode == 20:
            assert [x["mode"] for x in q["shadow"]] == [17, 18, 19]
            assert q["paid"] == q["logical"] == 0
            p0 = l0 = 0
            for x in q["shadow"]:
                z = copy.deepcopy(g)
                _, cc = ref133.replay(
                    z, key(h), start, empirical, x, x["mode"], oracle, Obligation
                )
                p0 += cc["extra_queries"]
                l0 += cc["logical133"]
            assert q["shadow_paid"] == p0 and q["shadow_logical"] == l0 <= 24
            ct["shadow_queries"] += p0
            ct["shadow_logical"] += l0
        else:
            k, c = ref133.replay(
                g, key(h), start, empirical, q, mode, oracle, Obligation
            )
            if k is not None:
                probe_keys.add(k)
            ct.update(c)

    imports_by = C.defaultdict(list)
    probes_by = {}
    trees = {}
    probe_keys = set()
    if m is not None:
        assert m["memory_before"] == len(memory)
        for x in m["imports"]:
            imports_by[x["at"]].append(x)
        for x in m["probes"]:
            assert x["at"] in (4, 12) and x["at"] not in probes_by and mode >= 7
            probes_by[x["at"]] = x
        assert sum(x["paid"] for x in m["probes"]) == m["proof_queries"] <= 32
        ct["proof_queries"] += m["proof_queries"]

    def apply_imports(at, k):
        for x in imports_by.pop(at, []):
            ck = tuple(x["key"])
            c = x["source"]
            assert ck in g.graph[k].values() and memory[rk(ck)] == c
            assert c["ply"] < len(h) and rk(tuple(c["key"])) == rk(ck)
            l, u = g.bounds().get(ck, UNKNOWN)
            v = c["value"]
            assert l != u and l <= v <= u
            g.values[ck] = (v, v)
            ct["imports"] += 1
            ct["cross_history_imports"] += tuple(c["key"]) != ck
            ct["symmetry_imports"] += rulekey(tuple(c["key"])) != rulekey(ck)
        if m is not None:
            bounds = g.bounds()
            for ck in g.graph[k].values():
                if rk(ck) in memory:
                    v = memory[rk(ck)]["value"]
                    assert bounds.get(ck, UNKNOWN) == (v, v)

    def actual_bounds():
        bs = g.bounds()
        return tuple(neg(bs.get(key(h + [a["mv"]]), UNKNOWN)) for a in start)

    ac = r.get("proof132", {}).get("acquisition")
    did_ac = False

    def replay_probe(at):
        nonlocal did_ac
        assert not probes_by  # old modes 7-9 not run here
        if at != 4 or ac is None or did_ac:
            return
        did_ac = True
        bs = actual_bounds()
        pool = sorted(
            (i for i in range(len(bs)) if pm.eligible(bs, i)),
            key=lambda i: (empirical[start[i]["mv"]][0], i),
            reverse=True,
        )
        if len(pool) < 2:
            assert (
                ac["skipped"] == "less_than_two"
                and ac["paid"] == ac["shadow_paid"] == 0
            )
            return
        vi = len(pool)
        pool = pool[:2]
        f = pm.feature(bs, pool, len(h), vi)
        assert ac["pool"] == pool and ac["feature"] == f and ac["viable"] == vi
        assert ac["pool_n"] == [empirical[start[i]["mv"]][0] for i in pool] and ac[
            "pool_w"
        ] == [empirical[start[i]["mv"]][1] for i in pool]
        assert ac["before"] == [list(v) for v in bs] and ac[
            "regret_before"
        ] == pm.regret(bs)
        if mode == 10:
            expected = list(range(4))
            sc = [0.0] * 4
            ns = 0
        elif mode == 14:
            expected = [0]
            sc = [0.0] * 4
            ns = 0
        else:
            i, sc, ns = pm.first(PANEL, f, bs, pool, mode == 13)
            expected = [] if i is None else [i]
        assert ac["support"] == ns and all(
            abs(x - y) < 1e-10 for x, y in zip(sc, ac["scores"])
        )
        actual = []
        cost = 0
        sec_support = 0
        for j, x in enumerate(ac["jobs"]):
            a = x["action"]
            assert j < len(expected) and a == expected[j]
            i = pool[a // 2]
            goal = -1 if a % 2 == 0 else 1
            ck = key(h + [start[i]["mv"]])
            assert list(ck) == x["key"] and x["goal"] == goal
            k0, k1, c = rulekey(ck)
            t = Obligation(k1, k0) if c else Obligation(k0, k1)
            l, u = t.run(goal, 16)
            o = [l, u, t.queries]
            assert (
                o == x["obs"]
                and list(t.pair()) == x["work_after"]
                and [list(v[:3]) for v in t.trace] == x["trace"]
            )
            actual.append(a)
            cost += t.queries
            ct["probe_jobs"] += 1
            ct["target_exact"] += l == u == goal
            ct["probe_exact"] += l == u
            ct["partial"] += l != u and (l, u) != UNKNOWN
            if mode != 10:
                ol, ou = g.bounds().get(ck, UNKNOWN)
                v = (max(l, ol), min(u, ou))
                assert v[0] <= v[1]
                g.values[ck] = v
                if v[0] == v[1]:
                    probe_keys.add(ck)
                after = actual_bounds()
                if j == 0:
                    if mode == 14 and pm.eligible(after, pool[1 - a // 2]):
                        expected.append((1 - a // 2) * 2)
                    elif mode == 13:
                        a2, sec_support = pm.second(PANEL, f, after, pool, a, o)
                        if a2 is not None:
                            expected.append(a2)
        assert actual == expected and ac["second_support"] == sec_support
        assert ac["paid"] == (0 if mode == 10 else cost) and ac["shadow_paid"] == (
            cost if mode == 10 else 0
        )
        assert cost <= (64 if mode == 10 else 32)
        after = actual_bounds()
        assert ac["after"] == [list(v) for v in after] and ac[
            "regret_after"
        ] == pm.regret(after)
        ct["extra_queries"] += ac["paid"]
        ct["shadow_queries"] += ac["shadow_paid"]
        ct["regret_gain"] += ac["regret_before"] - ac["regret_after"]
        ct["second_buys"] += mode != 10 and len(actual) == 2
        ct["first_buys"] += mode != 10 and bool(actual)
        ct["contexts"] += 1

    apply_imports(0, key(h))
    for at, s in enumerate(r["steps"]):
        replay_probe(at)
        replay133(at)
        path = s["path"]
        assert (
            path
            and len(set(h + path)) == len(h + path)
            and list(key(h + path)) == s["leaf_key"]
        )
        if mode != 3:
            bounds = g.bounds()
            for i, mv in enumerate(path):
                k = key(h + path[:i])
                c = key(h + path[: i + 1])
                assert g.graph[k][mv] == c
                a = neg(bounds.get(c, UNKNOWN))
                assert a[0] != a[1] and a[1] >= bounds[k][0]
            assert s["nn"] == 1
        v = tag(h + path)
        if s["nn"]:
            assert v is None
            g.add(h + path)
            apply_imports(at + 1, key(h + path))
        else:
            assert mode == 3 and v == s["leaf_value"]
        n, w = empirical[path[0]]
        assert (n, w) == (s["n_before"], s["w_before"])
        new = w + (-1) ** len(path) * s["leaf_value"]
        assert n + 1 == s["n_after"] and abs(new - s["w_after"]) < 1e-12
        empirical[path[0]] = [n + 1, s["w_after"]]
        ct["path_checks"] += len(path)
    replay_probe(len(r["steps"]))
    replay133(len(r["steps"]))
    assert (
        used133 == set(new_probes)
        and not imports_by
        and not probes_by
        and did_ac == (ac is not None)
    )
    assert all(empirical[a["mv"]] == [a["n"], a["w"]] for a in end)
    bs = g.bounds()
    actual = [
        neg(bs.get(key(h + [a["mv"]]), UNKNOWN))
        if mode != 3
        else neg(g.values.get(key(h + [a["mv"]]), UNKNOWN))
        for a in end
    ]
    if [list(x) for x in actual] != p["bounds"]:
        write(
            RUN / "BOUND_FAILURE133.json", dict(h=h, arm=arm, actual=actual, result=z)
        )
        raise AssertionError(
            (
                h,
                arm,
                [
                    (a["mv"], v, w)
                    for a, v, w in zip(end, actual, p["bounds"])
                    if list(v) != w
                ],
            )
        )
    l = max(x[0] for x in actual)
    u = max(x[1] for x in actual)
    assert p["root"] == [l, u]
    if m is not None:
        expected = {}
        for k in sorted(set(g.graph) | probe_keys):
            v = bs.get(k, UNKNOWN)
            if v[0] == v[1] and rk(k) not in memory:
                c = dict(key=list(k), value=v[0], ply=len(h), probe=k in probe_keys)
                if rk(k) not in expected and len(memory) + len(expected) < 4096:
                    expected[rk(k)] = c
        assert list(expected.values()) == m["exports"], (
            len(h),
            arm,
            list(expected.values()),
            m["exports"],
        )
        for rk, c in expected.items():
            memory[rk] = c
        assert len(memory) == m["memory_after"]
        ct["exports"] += len(expected)
        if 10 <= mode <= 14:
            assert r["proof132"]["aliases"] == len(
                set().union(*(orbit(tuple(c["key"])) for c in memory.values()))
            )
        if p133 is not None:
            assert p133["aliases"] == alias_count()
            ct["memory_after_sum"] += len(memory)
            ct["memory_peak"] = max(ct["memory_peak"], len(memory))
            ct["capacity_bound"] += len(memory) >= 4096

    def regret(i):
        return max([0] + [a[1] - actual[i][0] for j, a in enumerate(actual) if j != i])

    witnesses = [i for i in range(len(actual)) if regret(i) == 0]
    assert p["witness"] == (witnesses[0] if witnesses else None)
    i = r["recommended_idx"]
    assert r["best"] == end[i]["mv"] and regret(i) == p["chosen_regret"]
    if mode != 3:
        if witnesses:
            assert i == witnesses[0]
        else:
            assert i == max(
                (j for j in range(len(end)) if actual[j][1] >= l),
                key=lambda j: (end[j]["n"], j),
            )
    if p["stop"] == "exact_value":
        assert l == u and witnesses and i in witnesses
    if p["stop"] == "exact_decision":
        assert mode >= 5 and witnesses and i in witnesses
    if p["stop"] == "nn_cap":
        assert r["loop_calls"] == budget
    if p["stop"] == "visit_cap":
        assert r["additional"] == 4 * budget
    ct.update(
        nodes=p["nodes"],
        updates=p["updates"],
        scans=p["scans"],
        omitted=p["omitted"],
        free=r["additional"] - r["loop_calls"],
        decision=int(bool(witnesses)),
        stop_proof=int(p["stop"] in ("exact_value", "exact_decision")),
        non_singleton_stop=int(p["stop"] == "exact_decision"),
        regret=p["chosen_regret"],
        loop_ns=p["loop_ns"],
    )
    ct["bound_checks"] += len(end)
    return ct


class Side(b.Side):
    def __init__(self, a):
        super().__init__("W124_t1@32", "X1")
        self.a = a
        self.reset_game()

    def reset_game(self):
        self.first = True
        self.memory = {}

    def step(self, h, budget):
        m = dict(
            moves126=h,
            tt127=2,
            resident128=0,
            reset128=self.first or self.a == "Q",
            budget128=budget,
            model128=plan["model_sha"],
            contraction129=plan["arms"][self.a],
        )
        z = self.move(board(h), 1 if len(h) % 2 == 0 else -1, state_meta=m)
        self.first = False
        try:
            return z, verify(h, z, self.a, budget, self.memory)
        except Exception:
            write(
                RUN / "VERIFY_FAILURE133.json",
                dict(
                    h=h,
                    arm=self.a,
                    budget=budget,
                    result=z,
                    memory=list(self.memory.values()),
                ),
            )
            raise


def game(sides, h, a, black, budget):
    h = h.copy()
    start = h.copy()
    moves = []
    totals = {x: C.Counter() for x in sides}
    for x in sides.values():
        x.reset_game()
    while len(h) < 49:
        turn = 1 if len(h) % 2 == 0 else -1
        arm = black if turn == 1 else next(k for k in sides if k != black)
        z, ct = sides[arm].step(h, budget)
        totals[arm].update(ct)
        z["arm"] = arm
        moves.append(z)
        h.append(z["best"])
        if terminal(h) is not None:
            break
    winner = (
        (black if len(h) % 2 == 1 else next(k for k in sides if k != black))
        if terminal(h) == -1
        else None
    )
    return dict(
        start=start,
        black=black,
        winner=winner,
        moves=moves,
        totals=totals,
        score=0.5 if winner is None else float(winner == a),
    )


def run(split):
    import torch

    torch.set_num_threads(1)
    out = {}
    for a, base in plan["pairs"]:
        ss = {x: Side(x) for x in (a, base)}
        rows = []
        try:
            with (RUN / f"{split}_{a}_{base}.jsonl").open("w") as f:
                for r in plan["panels"][split]:
                    for black in (a, base):
                        g = game(ss, r["moves"], a, black, plan["budget"])
                        rows.append(g)
                        f.write(json.dumps(g, separators=(",", ":")) + "\n")
                        f.flush()
                        print(
                            split,
                            a,
                            black,
                            r["opening_id"],
                            g["score"],
                            len(g["moves"]),
                            flush=True,
                        )
        finally:
            for x in ss.values():
                x.close()
        total = {x: C.Counter() for x in ss}
        for g in rows:
            for x, t in g["totals"].items():
                total[x].update(t)
        out[a + "__" + base] = dict(
            games=len(rows),
            score=sum(g["score"] for g in rows) / len(rows),
            totals=total,
            physical_ratio=(total[a]["physical"] / total[a]["moves"])
            / (total[base]["physical"] / total[base]["moves"]),
            cpu_ratio=(total[a]["cpu_ms"] / total[a]["moves"])
            / (total[base]["cpu_ms"] / total[base]["moves"]),
        )
    write(D / f"SUMMARY_{split.upper()}133.json", out)
    print(json.dumps(out), flush=True)


def shadow(split):
    import torch

    torch.set_num_threads(1)
    ss = {"D0": Side("D"), "D1": Side("D")}
    try:
        with (RUN / f"shadow_{split}.jsonl").open("w") as f:
            for r in plan["panels"][split]:
                g = game(ss, r["moves"], "D0", "D0", plan["budget"])
                g["family"] = r["opening_id"]
                f.write(json.dumps(g, separators=(",", ":")) + "\n")
                f.flush()
                print("shadow", split, r["opening_id"], len(g["moves"]), flush=True)
    finally:
        for x in ss.values():
            x.close()


if __name__ == "__main__":
    if sys.argv[1] == "shadow":
        shadow(sys.argv[1])
    else:
        run(sys.argv[1])
