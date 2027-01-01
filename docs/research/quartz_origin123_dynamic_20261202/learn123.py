from checkpoint123 import *
import panel123 as p
import collections as C, statistics as st, math


def stats(ds):
    n = len(ds)
    m = float(sum(ds) / n) if n else 0.0
    return dict(
        n=n, mean=m, se=st.stdev(map(float, ds)) / math.sqrt(n) if n > 1 else None
    )


def fit(rows):
    second = [r for r in rows if r["opening"]["fold"] == "second"]
    first = [r for r in rows if r["opening"]["fold"] == "first"]
    assert len(second) == len(first) == 24
    second_table = []
    second_stats = []
    for labels in ("RFD", "VUJ"):
        table = []
        out = []
        for k in range(5):
            rs = [r for r in second if p.postbin(r["arms"][labels[0]]) == k]
            s = [
                stats([p.utility(r, a) - p.utility(r, labels[0]) for r in rs])
                for a in labels
            ]
            a = max(range(3), key=lambda a: s[a]["mean"])
            a = a if s[a]["n"] >= 4 and s[a]["mean"] > 0 else 0
            table.append(a)
            out.append(dict(stats=s, choice=a))
        second_table.append(table)
        second_stats.append(out)

    def resolve(r, a):
        if a not in "PQ":
            return a
        j = int(a == "Q")
        ls = ("RFD", "VUJ")[j]
        k = p.postbin(r["arms"][ls[0]])
        return ls[0] if k is None else ls[second_table[j][k]]

    first_table = [[], []]
    first_stats = []
    for k in range(4):
        rs = [
            r
            for r in first
            if p.ex.decision(r["arms"]["S"]) and p.first_bin(r["arms"]["S"]) == k
        ]
        s = [
            stats([p.utility(r, resolve(r, a)) - p.utility(r, "T") for r in rs])
            for a in "TSPQ"
        ]
        a = max(range(4), key=lambda a: s[a]["mean"])
        b = a if s[a]["n"] >= 4 and s[a]["mean"] > 0 else 0
        hs = [
            a
            for a in range(1, 4)
            if s[a]["n"] >= 6 and s[a]["mean"] > (s[a]["se"] or 0.0)
        ]
        h = max(hs, key=lambda a: s[a]["mean"] - (s[a]["se"] or 0.0)) if hs else 0
        first_table[0].append(b)
        first_table[1].append(h)
        first_stats.append(dict(stats=s, B=b, H=h))
    return dict(
        second=second_table,
        first=first_table,
        second_stats=second_stats,
        first_stats=first_stats,
        training_sha=sha(RUN / "CAUSALDEV123.jsonl"),
        scope="second and first fit on disjoint24 families; B empirical benefit relative T; H mean>SE heuristic; no safety guarantee",
    )


def table(m):
    def a(x):
        return "[" + ",".join(map(str, x)) + "]"

    return (
        "// Frozen actual two-fold causal training.\nconst SECOND123:[[usize;5];2]=["
        + ",".join(a(x) for x in m["second"])
        + "];\nconst FIRST123:[[usize;4];2]=["
        + ",".join(a(x) for x in m["first"])
        + "];\n"
    )


def run():
    m = fit(p.load("causaldev"))
    write(D / "MODEL123.json", m)
    (ROOT / "src/mcts/dynamic123_table.rs").write_text(table(m))
    print("LEARN123", json.dumps(m), flush=True)


if __name__ == "__main__":
    run()
