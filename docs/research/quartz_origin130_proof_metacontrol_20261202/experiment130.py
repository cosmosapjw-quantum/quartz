from checkpoint130 import *
import random, collections as C, math, time
import numpy as np

sys.path.insert(0, str(ROOT / "scripts/p2"))
sys.path.insert(0, str(ROOT / "docs/research/quartz_origin127_typed_identity_20261202"))
import p2bench as b
from math127 import key as exact_key

sys.path.insert(0, str(ROOT / "docs/research/quartz_origin112_incremental_20261202"))
from delta112 import dec, terminal as bit_terminal
from functools import lru_cache

plan = read(D / "PLAN130.json")
os.environ.update(
    QUARTZ_DISABLE_NN_CACHE="1",
    QUARTZ_NO_COMPILE="1",
    QUARTZ_DISABLE_ASYNC_PIPELINE="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
b.RUST_BINARY = str(RUN / "mcts_demo130")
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
            if v is not None:
                self.values[ck] = (v, v)
        self.graph[k] = children

    def bounds(self):
        out = self.values.copy()
        for k in sorted(
            self.graph, key=lambda k: (k[0] | k[1]).bit_count(), reverse=True
        ):
            vals = [neg(out.get(c, UNKNOWN)) for c in self.graph[k].values()]
            out[k] = (max(x[0] for x in vals), max(x[1] for x in vals))
        return out


def verify(h, z, arm, budget):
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
    for s in r["steps"]:
        path = s["path"]
        assert (
            path
            and len(set(h + path)) == len(h + path)
            and list(key(h + path)) == s["leaf_key"]
        )
        if mode != 3:
            bounds = g.bounds()
            for i, m in enumerate(path):
                k = key(h + path[:i])
                c = key(h + path[: i + 1])
                assert g.graph[k][m] == c
                a = neg(bounds.get(c, UNKNOWN))
                assert a[0] != a[1] and a[1] >= bounds[k][0]
            assert s["nn"] == 1
        v = tag(h + path)
        if s["nn"]:
            assert v is None
            g.add(h + path)
        else:
            assert mode == 3 and v == s["leaf_value"]
        n, w = empirical[path[0]]
        assert (n, w) == (s["n_before"], s["w_before"])
        new = w + (-1) ** len(path) * s["leaf_value"]
        assert n + 1 == s["n_after"] and abs(new - s["w_after"]) < 1e-12
        empirical[path[0]] = [n + 1, s["w_after"]]
        ct["path_checks"] += len(path)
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
            RUN / "BOUND_FAILURE130.json", dict(h=h, arm=arm, actual=actual, result=z)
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
        assert mode == 5 and witnesses and i in witnesses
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

    def step(self, h, budget):
        m = dict(
            moves126=h,
            tt127=2,
            resident128=0,
            reset128=True,
            budget128=budget,
            model128=plan["model_sha"],
            contraction129=plan["arms"][self.a],
        )
        z = self.move(board(h), 1 if len(h) % 2 == 0 else -1, state_meta=m)
        return z, verify(h, z, self.a, budget)


def game(sides, h, a, black, budget):
    h = h.copy()
    start = h.copy()
    moves = []
    totals = {x: C.Counter() for x in sides}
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
        out[a] = dict(
            games=len(rows),
            score=sum(g["score"] for g in rows) / len(rows),
            totals=total,
            physical_ratio=(total[a]["physical"] / total[a]["moves"])
            / (total[base]["physical"] / total[base]["moves"]),
            cpu_ratio=(total[a]["cpu_ms"] / total[a]["moves"])
            / (total[base]["cpu_ms"] / total[base]["moves"]),
        )
    write(D / f"SUMMARY_{split.upper()}130.json", out)
    print(json.dumps(out), flush=True)


def timing():
    import torch

    torch.set_num_threads(1)
    out = []
    ss = {x: Side(x) for x in plan["arms"]}
    try:
        for budget in (16, 32, 64):
            for r in plan["panels"]["timing"]:
                # Coupled actual positions evolve using baseline move only.
                h = r["moves"].copy()
                for _ in range(5):
                    for x in ss:
                        z, ct = ss[x].step(h, budget)
                        out.append(
                            dict(arm=x, h=h.copy(), budget=budget, ct=ct, result=z)
                        )
                        if x == "B":
                            mv = z["best"]
                    h.append(mv)
                    if terminal(h) is not None:
                        break
    finally:
        for x in ss.values():
            x.close()
    write(RUN / "TIMING130.json", out)
    totals = {}
    for budget in (16, 32, 64):
        totals[str(budget)] = {}
        for x in ss:
            c = C.Counter()
            for r in out:
                if r["budget"] == budget and r["arm"] == x:
                    c.update(r["ct"])
            totals[str(budget)][x] = c
    write(D / "TIMING_SUMMARY130.json", totals)
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "timing":
        timing()
    else:
        run(sys.argv[1])
