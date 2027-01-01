from checkpoint138 import *
from collections import defaultdict, Counter
from functools import lru_cache
from statistics import mean

P = read(D / "PLAN138.json")
ARMS = P["arms"]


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
    m = read(D / f"RUN_{split.upper()}138.json")
    rows = []
    assert m["binary_sha"] == sha(RUN / "mcts_demo138")
    for v in m["results"]:
        raw = RUN / f"{split}_{v['lane']}.jsonl"
        assert sha(raw) == v["raw_sha"]
        assert sha(RUN / f"{split}_{v['lane']}.stderr.log") == v["stderr_sha"]
        r = [json.loads(s) for s in raw.read_text().splitlines() if s.strip()]
        assert len(r) == v["rows"]
        if v["status"] == "PASS":
            rows += r
    return rows, m


LINES = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)


def ttt_state(h):
    b = [0] * 9
    for i, m in enumerate(h):
        assert b[m] == 0 and not any(b[a] and b[a] == b[c] == b[d] for a, c, d in LINES)
        b[m] = 1 if i % 2 == 0 else -1
    return tuple(b)


@lru_cache(None)
def ttt_value(b, side):
    if any(b[a] and b[a] == b[c] == b[d] for a, c, d in LINES):
        return -1
    if 0 not in b:
        return 0
    return max(
        -ttt_value(b[:i] + (side,) + b[i + 1 :], -side)
        for i, v in enumerate(b)
        if not v
    )


def c4_board(h):
    b = [[0] * 6 for _ in range(7)]

    def win(c, r, s):
        return any(
            1 + sum(count(c, r, s, dx * k, dy * k) for k in (1, -1)) >= 4
            for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1))
        )

    def count(c, r, s, dx, dy):
        n = 0
        c += dx
        r += dy
        while 0 <= c < 7 and 0 <= r < 6 and b[c][r] == s:
            n += 1
            c += dx
            r += dy
        return n

    for j, c in enumerate(h):
        assert 0 <= c < 7 and 0 in b[c]
        r = b[c].index(0)
        s = 1 if j % 2 == 0 else -1
        b[c][r] = s
        assert not win(c, r, s), "terminal opening"
    return [c for c in range(7) if 0 in b[c]]


def oracle():
    seq = (RUN / "c4_sequences138.txt").read_text().splitlines()
    lines = (RUN / "c4_oracle138.txt").read_text().splitlines()
    out = {}
    for line in lines:
        k, *v = line.split()
        assert k in seq and len(v) == 7
        vv = list(map(int, v))
        assert k not in out or out[k] == vv
        out[k] = vv
    assert all(k in out for k in seq)
    return out


def labels(r, o):
    h = r["history"]
    base = r["arms"]["B"]
    legal = base["legal"]
    l = r["lane"]
    if l == "tictactoe":
        b = ttt_state(h)
        assert sorted(legal) == [i for i, v in enumerate(b) if not v]
        s = 1 if len(h) % 2 == 0 else -1
        return [-ttt_value(b[:i] + (s,) + b[i + 1 :], -s) for i in legal]
    if l == "gravity_connect4":
        assert sorted(legal) == c4_board(h)
        v = o["".join(str(i + 1) for i in h)]
        assert [i for i, x in enumerate(v) if x != -1000] == sorted(legal)
        return [(v[i] > 0) - (v[i] < 0) for i in legal]
    return None


def check(q):
    n = len(q["legal"])
    i = q["best_index"]
    assert n and len(q["bounds"]) == n and len(set(q["legal_debug"])) == n
    assert (
        0 <= i < n
        and q["best"] == q["legal"][i]
        and q["best_debug"] == q["legal_debug"][i]
    )
    assert 0 <= q["visits"] <= q["cap"] and 0 <= q["evals"] <= q["visits"] + 1
    assert q["observed"]["nodes"] <= 192 and q["paid"]["nodes"] <= 96
    assert q["guard"]["nodes"] <= n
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
    assert all(
        p["at"] <= q["visits"] and p["evals"] <= p["at"] + 1 for p in q["prefix"]
    )
    assert q["thread_cpu_ns"] >= 0 and q["wall_ns"] >= 0


def common(r, v):
    a = r["arms"]
    b = a["B"]
    qs = [*a.values(), *r.get("reset", {}).values()]
    for q in qs:
        assert q["legal_debug"] == b["legal_debug"] and q["legal"] == b["legal"]
        if v is not None:
            assert all(l <= x <= u for (l, u), x in zip(q["bounds"], v))
            if q["certificate"]:
                assert v[q["best_index"]] == max(v)
    c = [
        (max(q["bounds"][i][0] for q in qs), min(q["bounds"][i][1] for q in qs))
        for i in range(len(b["legal"]))
    ]
    assert all(l <= u for l, u in c)
    return [(x, x) for x in v] if v is not None else c


def regret(q, bs):
    i = q["best_index"]
    return max(0, max([u for j, (_, u) in enumerate(bs) if j != i] or [-1]) - bs[i][0])


def work(q):
    return sum(q[k]["nodes"] for k in ("guard", "observed", "paid"))


# Design score, not measured conversion rate or exact WDL on unknown games.
def score(q, b, bs):
    return (
        0.25 * (b["evals"] - q["evals"]) / (b["cap"] + 1)
        + 0.25 * (regret(b, bs) - regret(q, bs))
        - 0.04 * (work(q) - work(b)) / 288
    )


def avg(xs):
    return mean(xs) if xs else 0.0


def macro(blocks):
    # group -> seed -> average across rule/evaluator lanes, then equal game weights
    g = defaultdict(lambda: defaultdict(list))
    for l, s, v in blocks:
        g[group(l)][s].append(v)
    return {k: avg([avg(a) for a in seeds.values()]) for k, seeds in sorted(g.items())}


def sig(q):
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
            "guard",
            "observed",
            "paid",
        )
    ]


def summarize(split):
    rows, manifest = load(split)
    o = oracle()
    by = defaultdict(list)
    scores = {a: [] for a in ARMS}
    mem = {a: [] for a in ("R", "M")}
    count = Counter()
    exact = Counter()
    facts = 0
    for r in rows:
        if r["type"] == "opponent":
            check(r["receipt"])
            count["opponent"] += 1
            facts += r["receipt"]["new_facts"]
            continue
        assert r["type"] == "root" and set(r["arms"]) == set(ARMS)
        a = r["arms"]
        b = a["B"]
        v = labels(r, o)
        bs = common(r, v)
        l = r["lane"]
        count["roots"] += 1
        if v is not None:
            exact[l] += 1
        if r["root"] == 0:
            assert sig(a["S"]) == sig(a["R"]) and sig(a["T"]) == sig(a["M"])
        for k, q in a.items():
            check(q)
            count["root_receipts"] += 1
            facts += q["new_facts"]
            if v is not None:
                count["oracle_receipts"] += 1
            by[l, k].append(
                dict(
                    evals=q["evals"],
                    visits=q["visits"],
                    cert=int(q["certificate"]),
                    regret=regret(q, bs),
                    work=work(q),
                    paid=q["paid"]["nodes"],
                    observed=q["observed"]["nodes"],
                    fresh=q["paid"]["fresh"],
                    hits=q["paid"]["hits"],
                    applies=sum(q[j]["applies"] for j in ("guard", "observed", "paid")),
                    legal_calls=sum(
                        q[j]["legal_calls"] for j in ("guard", "observed", "paid")
                    ),
                    cpu=q["thread_cpu_ns"],
                    wall=q["wall_ns"],
                    score=score(q, b, bs),
                    exact_best=int(v[q["best_index"]] == max(v))
                    if v is not None
                    else 0,
                )
            )
            scores[k].append((l, r["family"], score(q, b, bs)))
        if r["root"] == 1:
            assert set(r["reset"]) == {"R", "M"}
            for k, q in r["reset"].items():
                check(q)
                count["reset_receipts"] += 1
                facts += q["new_facts"]
                assert q["memory_before"] == 0
                assert sig(q) == sig(a["S" if k == "R" else "T"])
                mem[k].append(
                    dict(
                        lane=l,
                        seed=r["family"],
                        saved=q["evals"] - a[k]["evals"],
                        retained=a[k]["memory_before"],
                        score=score(a[k], q, bs),
                        work=work(a[k]) - work(q),
                    )
                )
    totals = {}
    for (l, k), rs in by.items():
        totals.setdefault(l, {})[k] = {
            **{j: sum(v[j] for v in rs) for j in rs[0]},
            "roots": len(rs),
        }
    groups = {a: macro(v) for a, v in scores.items()}
    mm = {a: avg(list(g.values())) for a, g in groups.items()}
    aliases = {}
    for a in ARMS:
        for b in ARMS[: ARMS.index(a)]:
            if all(
                sig(r["arms"][a]) == sig(r["arms"][b])
                for r in rows
                if r["type"] == "root"
            ):
                aliases[a] = b
                break
    summary = dict(
        split=split,
        counts=dict(count),
        exact_roots=dict(exact),
        new_facts=facts,
        lanes=totals,
        group_scores=groups,
        macro=mm,
        aliases=aliases,
        memory={
            a: dict(
                roots=len(v),
                saved=sum(x["saved"] for x in v),
                retained=sum(x["retained"] for x in v),
                work_delta=sum(x["work"] for x in v),
                group_scores=macro([(x["lane"], x["seed"], x["score"]) for x in v]),
            )
            for a, v in mem.items()
        },
        scope="Exact regret on TTT/C4; shared interval upper-bound regret otherwise; designed node price .04/288, normalized evaluator saving .25/(cap+1), regret .25; not CPU price, not strength.",
    )
    write(D / f"SUMMARY_{split.upper()}138.json", summary)
    print(
        split,
        summary["counts"],
        summary["exact_roots"],
        "macro",
        mm,
        "memory",
        summary["memory"],
        "aliases",
        aliases,
        flush=True,
    )
    return summary


def fit(s):
    g = s["group_scores"]
    groups = list(g["B"])
    raw = max(ARMS, key=lambda a: s["macro"][a])
    fold = []
    for held in groups:
        a = max(ARMS, key=lambda a: avg([v for k, v in g[a].items() if k != held]))
        fold.append(dict(held=held, choice=a, score=g[a][held]))
    cv = avg([x["score"] for x in fold])
    choice = raw if s["macro"][raw] > 0 and cv > 0 else "B"
    o = dict(
        choice=choice,
        raw_choice=raw,
        leave_game_family_out=fold,
        crossfit=cv,
        calibration_sha=sha(D / "SUMMARY_CALIBRATION138.json"),
        scope="candidate set fixed; calibration only fit; both raw panels collected before fit, holdout outcomes not used in selector; diagnostic arena T if B fallback",
    )
    write(D / "MODEL138.json", o)
    print("MODEL", o, flush=True)


def arena():
    rows, m = load("arena")
    t = {}
    pairs = defaultdict(list)
    receipts = 0
    facts = 0
    for r in rows:
        assert r["type"] == "game"
        l = r["lane"]
        a = r["candidate"]
        assert len(r["moves"]) == len(r["history"]) - r["initial_plies"]
        assert r["terminal"] == (r["candidate_wdl"] is not None)
        z = t.setdefault(
            l,
            dict(
                games=0,
                terminal=0,
                wins=0,
                draws=0,
                losses=0,
                censored=0,
                moves={"B": 0, a: 0},
                evals={"B": 0, a: 0},
                nodes={"B": 0, a: 0},
                cpu={"B": 0, a: 0},
            ),
        )
        z["games"] += 1
        v = r["candidate_wdl"]
        if v is None:
            z["censored"] += 1
        else:
            z["terminal"] += 1
            z[{1: "wins", 0: "draws", -1: "losses"}[v]] += 1
        pairs[l, r["family"]].append(v)
        for j, u in enumerate(r["moves"]):
            q = u["receipt"]
            check(q)
            k = q["arm"]
            assert q["best"] == r["history"][r["initial_plies"] + j]
            assert k == (a if u["player"] == r["candidate_player"] else "B")
            receipts += 1
            facts += q["new_facts"]
            z["moves"][k] += 1
            z["evals"][k] += q["evals"]
            z["nodes"][k] += work(q)
            z["cpu"][k] += q["thread_cpu_ns"]
    complete = {l: [] for l in t}
    for (l, f), v in pairs.items():
        assert len(v) == 2
        if all(x is not None for x in v):
            complete[l].append(avg([(x + 1) / 2 for x in v]))
    o = dict(
        lanes=t,
        receipts=receipts,
        new_facts=facts,
        complete_pairs={
            l: dict(n=len(v), score=avg(v) if v else None) for l, v in complete.items()
        },
        status={v["lane"]: v["status"] for v in m["results"]},
        scope="12-ply cap; nonterminal censored, not draws; descriptive per-lane cost, outcome only complete pairs",
    )
    write(D / "SUMMARY_ARENA138.json", o)
    print(
        "ARENA",
        receipts,
        {
            k: sum(z[k] for z in t.values())
            for k in ("games", "terminal", "wins", "draws", "losses", "censored")
        },
        flush=True,
    )


if __name__ == "__main__":
    sp = sys.argv[1]
    if sp == "arena":
        arena()
    else:
        s = summarize(sp)
        if sp == "calibration":
            fit(s)
