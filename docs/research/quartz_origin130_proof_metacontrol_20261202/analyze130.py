from checkpoint130 import *
from collections import Counter
from itertools import product
import statistics as st, math


def quant(a, q):
    a = sorted(a)
    return a[round((len(a) - 1) * q)]


def paired(split, arm):
    rows = [
        json.loads(x) for x in (RUN / f"{split}_{arm}_B.jsonl").read_text().splitlines()
    ]
    groups = {}
    stops = Counter()
    for g in rows:
        groups.setdefault(tuple(g["start"]), []).append(g)
        for z in g["moves"]:
            r = z["meta"]["resident128"]
            stops[
                z["arm"]
                + ":"
                + ("old_root_cert" if r["certificate"] else r["proof130"]["stop"])
            ] += 1
    assert all(len(g) == 2 for g in groups.values())
    scores = [sum(v["score"] for v in g) / 2 for g in groups.values()]
    n = len(scores)
    bs = [sum(scores[i] for i in jj) / n for jj in product(range(n), repeat=n)]
    totals = read(D / f"SUMMARY_{split.upper()}130.json")[arm]
    return dict(
        scores=scores,
        means=st.mean(scores),
        bootstrap_95=[quant(bs, 0.025), quant(bs, 0.975)],
        scope="descriptive opening-family bootstrap; small n, not preregistered P2/noninferiority",
        stops=stops,
        totals=totals,
    )


out = {s: {a: paired(s, a) for a in ("P", "Q")} for s in ("dev", "arena")}
raw = read(RUN / "TIMING130.json")
prefix = Counter()
witness = []
for i in range(0, len(raw), 3):
    b, p, q = raw[i : i + 3]
    assert [x["arm"] for x in (b, p, q)] == ["B", "P", "Q"]
    assert p["h"] == q["h"] == b["h"] and p["budget"] == q["budget"] == b["budget"]
    r = p["result"]["meta"]["resident128"]
    z = q["result"]["meta"]["resident128"]
    if r["certificate"]:
        assert z["certificate"] and b["result"]["meta"]["resident128"]["certificate"]
        prefix["common_root_cert"] += 1
        continue
    assert r["steps"][: len(z["steps"])] == z["steps"]
    prefix["noncertificate_prefix"] += 1
    prefix["saved_nn"] += r["calls"] - z["calls"]
    if z["proof130"]["stop"] == "exact_decision":
        prefix["new_non_singleton"] += 1
        if len(witness) < 4:
            witness.append(
                dict(
                    h=p["h"],
                    budget=p["budget"],
                    Q_bound=z["proof130"]["root"],
                    Q_best=z["best"],
                    Q_calls=z["calls"],
                    P_calls=r["calls"],
                    P_stop=r["proof130"]["stop"],
                    Q_action=z["proof130"]["bounds"][z["recommended_idx"]],
                )
            )
out["timing_prefix"] = dict(prefix=prefix, witnesses=witness)
first = read(D / "TIMING_SUMMARY130.json")
second = read(D / "REPRO_SUMMARY130.json")
out["timing"] = {}
for k, vals in first.items():
    out["timing"][k] = {
        a: dict(
            physical_ratio=vals[a]["physical"] / vals["B"]["physical"],
            cpu_ratio=vals[a]["cpu_ms"] / vals["B"]["cpu_ms"],
            repro_cpu_ratio=second["totals"][k][a]["cpu_ms"]
            / second["totals"][k]["B"]["cpu_ms"],
            regret_mean=vals[a]["regret"] / vals[a]["moves"],
            proof_stop=vals[a]["stop_proof"],
            non_singleton=vals[a]["non_singleton_stop"],
        )
        for a in ("P", "Q")
    }
out["repro_semantic_matches"] = second["matches"]
write(D / "AUDIT130.json", out)
print(
    json.dumps(
        {
            "arena": {
                a: {k: v for k, v in t.items() if k != "totals"}
                for a, t in out["arena"].items()
            },
            "timing": out["timing"],
            "prefix": out["timing_prefix"],
            "matches": out["repro_semantic_matches"],
        },
        indent=2,
    )
)
