from checkpoint141 import *
from collections import defaultdict, Counter
from statistics import mean, median

P = read(D / "PLAN141.json")


def group(l):
    return (
        "gomoku"
        if l.startswith(("gomoku", "rapfi"))
        else "go"
        if l.startswith("go")
        else "chess"
        if l.startswith("chess")
        else l
    )


def load(split):
    m = read(D / f"RUN_{split.upper()}141.json")
    rows = []
    assert m["binary_sha"] == sha(RUN / "mcts_demo141")
    for v in m["results"]:
        p = RUN / v["raw"]
        assert sha(p) == v["raw_sha"] and sha(RUN / v["stderr"]) == v["stderr_sha"]
        if v["status"] == "PASS":
            rr = [json.loads(l) for l in p.open() if l.strip()]
            assert len(rr) == v["rows"]
            for r in rr:
                r["_opt"] = v["opt"]
                rows.append(r)
    return rows, m


def check(q):
    n = len(q["legal"])
    assert (
        n
        == len(q["bounds"])
        == len(q["counts"])
        == len(q["empirical"])
        == len(q["legal_debug"])
    )
    i = q["best_index"]
    assert (
        0 <= i < n
        and q["best"] == q["legal"][i]
        and q["best_debug"] == q["legal_debug"][i]
    )
    assert len(set(q["legal_debug"])) == n
    assert 0 <= q["evals"] <= q["visits"] + 1 and 0 <= q["visits"] <= q["cap"]
    assert all(isinstance(x, int) and x >= 0 for x in q["counts"])
    v = sum(q["counts"])
    assert v <= q["visits"]
    if v:
        assert all(abs(x / v - p) < 1e-6 for x, p in zip(q["counts"], q["empirical"]))
    else:
        assert q["empirical"][i] == 1
    assert (
        abs(sum(q["empirical"]) - 1) < 1e-5
        and -1.000001 <= q["empirical_value"] <= 1.000001
    )
    assert q["observed"]["nodes"] <= 192 and q["paid"]["nodes"] <= 96
    for k in ("guard", "observed", "paid"):
        w = q[k]
        assert w["fresh"] + w["hits"] == w["nodes"] and all(x >= 0 for x in w.values())
    assert (
        q["memory_after"]
        == q["memory_before"] + q["new_facts"]
        == q["fact_audit"]
        <= 4096
    )
    assert len(q["facts"]) == q["new_facts"]
    assert len({tuple(f["suffix"]) for f in q["facts"]}) == q["new_facts"]
    assert all(f["v"] in (-1, 0, 1) for f in q["facts"])
    assert all((l, u) == (-1, 1) or l == u in (-1, 0, 1) for l, u in q["bounds"])
    if q["certificate"]:
        assert q["bounds"][i][0] >= max(
            [u for j, (_, u) in enumerate(q["bounds"]) if j != i] or [-1]
        )
    assert q["thread_cpu_ns"] >= 0 and q["child_cpu_ns"] >= 0 and q["wall_ns"] > 0


def sem(q):
    return [
        q[k]
        for k in (
            "best_debug",
            "evals",
            "visits",
            "bounds",
            "certificate",
            "stop",
            "prefix",
            "facts",
            "counts",
            "empirical_value",
            "guard",
            "observed",
            "paid",
            "purchase",
            "memory_before",
            "memory_after",
        )
    ]


def common(qs):
    bs = [
        (max(q["bounds"][i][0] for q in qs), min(q["bounds"][i][1] for q in qs))
        for i in range(len(qs[0]["legal"]))
    ]
    assert all(l <= u for l, u in bs)
    assert all(q["legal_debug"] == qs[0]["legal_debug"] for q in qs)
    return bs


def regret(q, bs):
    return max(
        0,
        max([u for j, (_, u) in enumerate(bs) if j != q["best_index"]] or [-1])
        - bs[q["best_index"]][0],
    )


def cpu(q):
    return q["thread_cpu_ns"] + q["child_cpu_ns"]


def work(q):
    return sum(q[k]["nodes"] for k in ("guard", "observed", "paid"))


def check140(q):
    check(q)
    assert len(q["q_est"]) == len(q["counts"])
    for n, v in zip(q["counts"], q["q_est"]):
        assert (v is None) == (n == 0)
        if v is not None:
            assert math.isfinite(v) and -1.000001 <= v <= 1.000001
    for x in q["meta140"]:
        assert x["at"] <= q["visits"] and x["n"] <= x["total_n"]
        assert abs(x["share"] - (x["n"] / x["total_n"] if x["total_n"] else 0)) < 1e-12
        assert x["best_debug"] in q["legal_debug"]
    z = q["hint140"]
    assert 0 <= z["skips"] <= z["checks"] <= 4 and z["reads"] >= 0
    if q["stop"] == "approximate_halt":
        assert q["arm"] == "V" and not q["certificate"] and q["visits"] < q["cap"]
        t, p = q["stop_gate140"]
        last = q["meta140"][-1]
        assert (
            last["at"] == t
            and last["share"] >= p
            and q["best_debug"] == last["best_debug"]
        )
