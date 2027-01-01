from checkpoint122 import *
import panel122 as p
from math122 import gibbs, kl
import collections as C, math, random


def fit(rows):
    A = p.FIXED
    # Constant and two predeclared split stumps; no repeated constant policies.
    rules = [(a,) * 4 for a in range(8)]
    typ = ["constant"] * 8
    for split in (0, 1):
        for a in range(8):
            for b in range(8):
                if a != b:
                    rules.append(
                        tuple(
                            b if (k >> 1 if split == 0 else k & 1) else a
                            for k in range(4)
                        )
                    )
                    typ.append("depth" if split == 0 else "gap")
    assert len(rules) == 120 and len(set(rules)) == 120
    mass = read(D / "MATHHARNESS122.json")["seq122_stage_history"][0]["masses"]
    prior = [mass[a] for a in A]
    q = [
        prior[r[0]] if t == "constant" else prior[r[0]] * prior[r[-1]]
        for r, t in zip(rules, typ)
    ]
    for group, frac in (("constant", 0.5), ("depth", 0.25), ("gap", 0.25)):
        z = sum(x for x, t in zip(q, typ) if t == group)
        q = [x * frac / z if t == group else x for x, t in zip(q, typ)]
    V = [
        sum(float(p.utility(row, A[r[p.state_bin(row["arms"]["S"])]])) for row in rows)
        / len(rows)
        for r in rules
    ]
    best = max(range(len(rules)), key=lambda i: V[i])
    dist, z = gibbs(V, q, 0.05)
    table = [
        [sum(w for r, w in zip(rules, dist) if r[k] == a) for a in range(8)]
        for k in range(4)
    ]
    assert all(abs(sum(x) - 1) < 1e-10 for x in table)
    return dict(
        arms=list(A),
        rules=[list(x) for x in rules],
        types=typ,
        prior=q,
        values=V,
        posterior=dist,
        best_index=best,
        choice=list(rules[best]),
        dist=table,
        tau=0.05,
        log_partition=z,
        kl=kl(dist, q),
        train_ewm=V[best],
        train_gibbs=sum(x * y for x, y in zip(dist, V)),
        train_counts=dict(C.Counter(p.state_bin(r["arms"]["S"]) for r in rows)),
        training_sha=sha(RUN / "CAUSALDEV122.jsonl"),
    )


def table(m):
    def fl(x):
        return format(x, ".17e")

    return (
        "// Fitted exclusively to frozen actual complete training panel.\nconst CHOICE122:[usize;4]=["
        + ",".join(map(str, m["choice"]))
        + "];\nconst DIST122:[[f64;8];4]=[\n"
        + ",\n".join("    [" + ",".join(map(fl, x)) + "]" for x in m["dist"])
        + "\n];\n"
    )


def run():
    m = fit(p.load("causaldev"))
    write(D / "MODEL122.json", m)
    (ROOT / "src/mcts/intervention122_table.rs").write_text(table(m))
    print(
        "LEARN122",
        json.dumps(
            {
                k: m[k]
                for k in (
                    "choice",
                    "dist",
                    "train_counts",
                    "train_ewm",
                    "train_gibbs",
                    "kl",
                    "best_index",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
