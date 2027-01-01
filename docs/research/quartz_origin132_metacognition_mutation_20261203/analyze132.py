from checkpoint132 import *
from collections import Counter
import random


def main():
    out = {}
    credit_rows = []
    for f in sorted(RUN.glob("arena_*.jsonl")):
        a, b = f.stem.split("_")[1:]
        games = [json.loads(l) for l in f.open()]
        fam = {}
        for g in games:
            fam.setdefault(tuple(g["start"]), []).append(g)
        counts = Counter()
        witness = []
        scores = []
        for h, gs in fam.items():
            assert len(gs) == 2 and gs[0]["black"] != gs[1]["black"]
            c = {a: Counter(), b: Counter()}
            for g in gs:
                for k, t in g["totals"].items():
                    c[k].update(t)
            score = sum(g["score"] for g in gs) / 2
            scores.append(score)
            family = "O4_" + "_".join(map(str, h))
            r = dict(
                candidate=a,
                baseline=b,
                family=family,
                score=score,
                candidate_moves=c[a]["moves"],
                baseline_moves=c[b]["moves"],
                candidate_nn=c[a]["physical"],
                baseline_nn=c[b]["physical"],
                candidate_cpu=c[a]["cpu_ms"],
                baseline_cpu=c[b]["cpu_ms"],
                candidate_proof=c[a]["extra_queries"],
                baseline_proof=c[b]["extra_queries"],
            )
            if (a, b) != ("T", "S"):
                credit_rows.append(r)
            x, y = gs[0]["moves"], gs[1]["moves"]
            same = [z["best"] for z in x] == [z["best"] for z in y]
            counts["families"] += 1
            counts["same_complete_history"] += same
            for i, (z, t) in enumerate(zip(x, y)):
                zz, tt = (z, t) if z["arm"] == a else (t, z)
                counts["aligned_roots"] += 1
                counts["aligned_a_rows"] += zz["rows"]
                counts["aligned_b_rows"] += tt["rows"]
                m = zz["meta"]["resident128"].get("proof132", {}).get("acquisition")
                if m and m.get("paid", 0) > 0:
                    counts["aligned_purchase_roots"] += 1
                    if tt["rows"] != zz["rows"] or m.get("regret_after", 0) < m.get(
                        "regret_before", 0
                    ):
                        witness.append(
                            dict(
                                history=list(h) + [q["best"] for q in x[:i]],
                                a_rows=zz["rows"],
                                b_rows=tt["rows"],
                                chosen_a=zz["best"],
                                chosen_b=tt["best"],
                                acquisition=m,
                            )
                        )
                if z["best"] != t["best"]:
                    counts["divergent_first_moves"] += 1
                    break
        rng = random.Random(132)
        bs = sorted(
            sum(rng.choice(scores) for _ in scores) / len(scores) for _ in range(3000)
        )
        out[a + "__" + b] = dict(
            counts=counts,
            scores=scores,
            descriptive_bootstrap95=[bs[75], bs[2924]],
            witnesses=witness[:6],
        )
    write(
        D / "ARENA_AUDIT132.json",
        dict(
            contrasts=out,
            credit_rows=credit_rows,
            scope="20 family blocks reused across contrasts; no population noninferiority. Aligned roots counted until first divergent move.",
        ),
    )
    print(json.dumps({k: v["counts"] for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
