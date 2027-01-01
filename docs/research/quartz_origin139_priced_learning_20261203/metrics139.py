from checkpoint139 import *
from collections import defaultdict, Counter
from statistics import mean, median

P = read(D / "PLAN139.json")
ARMS = P["search_arms"]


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
    m = read(D / f"RUN_{split.upper()}139.json")
    rows = []
    assert m["binary_sha"] == sha(RUN / "mcts_demo139")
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


def summary(split):
    rows, man = load(split)
    data = defaultdict(lambda: defaultdict(list))
    repeat = {}
    checks = 0
    cnt = Counter()
    for r in rows:
        l = r["lane"]
        typ = r["type"]
        cnt[typ] += 1
        if typ == "opponent":
            check(r["receipt"])
            continue
        a = r["arms"]
        assert set(a) == set(ARMS)
        for q in a.values():
            check(q)
        for x, y in P["parity"]:
            assert sem(a[x]) == sem(a[y])
            checks += 1
        if typ == "repeat":
            key = (l, r["family"], r["root"])
            assert key in repeat and all(sem(a[x]) == sem(repeat[key][x]) for x in ARMS)
            checks += len(ARMS)
        else:
            repeat[l, r["family"], r["root"]] = a
        bs = common(list(a.values()))
        for k, q in a.items():
            b = a["B"]
            data[l][k].append(
                dict(
                    family=r["family"],
                    root=r["root"],
                    repeat=typ == "repeat",
                    cap=q["cap"],
                    evals=q["evals"],
                    cert=int(q["certificate"]),
                    regret=regret(q, bs),
                    visits=q["visits"],
                    nodes=work(q),
                    paid=q["paid"]["nodes"],
                    cpu=cpu(q),
                    thread=q["thread_cpu_ns"],
                    child=q["child_cpu_ns"],
                    wall=q["wall_ns"],
                    wall_ratio=q["wall_ns"] / b["wall_ns"],
                    cpu_ratio=cpu(q) / max(1, cpu(b)),
                    regret_delta=regret(q, bs) - regret(b, bs),
                )
            )
    out = {}
    for l, aa in data.items():
        out[l] = {}
        for k, rs in aa.items():
            real = [r for r in rs if not r["repeat"]]
            # Reversed repeat is a technical measurement, not another opening.
            fam = defaultdict(list)
            for r in rs:
                fam[r["family"]].append(
                    0.5
                    * (
                        math.log(max(1e-12, r["wall_ratio"]))
                        + math.log(max(1e-12, r["cpu_ratio"]))
                    )
                )
            out[l][k] = dict(
                roots=len(real),
                **{
                    j: sum(r[j] for r in real)
                    for j in (
                        "evals",
                        "cert",
                        "regret",
                        "visits",
                        "nodes",
                        "paid",
                        "cpu",
                        "thread",
                        "child",
                        "wall",
                        "regret_delta",
                    )
                },
                cost_ratio=math.exp(mean(mean(v) for v in fam.values())),
                ns_per_eval=median(r["wall"] / max(1, r["evals"]) for r in real),
            )
    res = dict(
        split=split,
        lanes=out,
        counts=dict(cnt),
        parity_checks=checks,
        failed={
            x["lane"]: x["status"] for x in man["results"] if x["status"] != "PASS"
        },
        scope="measured ratio within lane; shared interval regret upper bound, not exact except certificates; repeats excluded from science counts",
    )
    write(D / f"SUMMARY_{split.upper()}139.json", res)
    return res


def select():
    s = summary("calibration")
    choices = {}
    for l, aa in s["lanes"].items():
        good = [
            k
            for k in ("F", "J")
            if aa[k]["cost_ratio"] < 0.98 and aa[k]["regret_delta"] <= 0
        ]
        choices[l] = min(good, key=lambda k: aa[k]["cost_ratio"]) if good else "B"
    write(
        D / "SELECTION139.json",
        dict(
            choices=choices,
            calibration_sha=sha(D / "SUMMARY_CALIBRATION139.json"),
            prices={l: a["B"]["ns_per_eval"] for l, a in s["lanes"].items()},
            scope="frozen from calibration only, deterministic selection rule .98 cost ratio and non-increased shared interval regret; per-lane routing, not per-state posterior",
        ),
    )
    print("SELECTION", choices, flush=True)
    print("CAL", s["counts"], s["parity_checks"], s["failed"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "calibration":
        select()
    else:
        s = summary(sys.argv[1])
        print("SUMMARY", s["counts"], s["parity_checks"], s["failed"], flush=True)
