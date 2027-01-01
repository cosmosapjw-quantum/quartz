from checkpoint133 import *
from collections import Counter, defaultdict
import random


def receipt(z):
    return z["meta"]["resident128"]


def parity(a, b):
    # Same deterministic native search except storage bookkeeping, mode and time.
    if a["best"] != b["best"] or a["rows"] != b["rows"] or a["it"] != b["it"]:
        return False
    x, y = receipt(a), receipt(b)
    if x["certificate"] or y["certificate"]:
        return x["certificate"] == y["certificate"] and x["key"] == y["key"]
    p, q = x["proof130"].copy(), y["proof130"].copy()
    for k in ("mode", "loop_ns"):
        p.pop(k)
        q.pop(k)
    return (
        p == q
        and x["steps"] == y["steps"]
        and x["end"] == y["end"]
        and x["start"] == y["start"]
        and x["proof131"]["imports"] == y["proof131"]["imports"]
        and x["proof131"]["exports"] == y["proof131"]["exports"]
    )


def audit(split):
    plan = read(D / "PLAN133.json")
    out = {}
    credit_rows = []
    for a, b in plan["pairs"]:
        f = RUN / f"{split}_{a}_{b}.jsonl"
        games = [json.loads(l) for l in f.open()]
        fam = {}
        for g in games:
            fam.setdefault(tuple(g["start"]), []).append(g)
        assert len(fam) == len(plan["panels"][split]) and set(fam) == {
            tuple(x["moves"]) for x in plan["panels"][split]
        }
        counts = Counter()
        scores = []
        witness = []
        memory = {k: Counter() for k in (a, b)}
        for h, gs in sorted(fam.items()):
            assert len(gs) == 2 and {g["black"] for g in gs} == {a, b}
            c = {a: Counter(), b: Counter()}
            for g in gs:
                for k, t in g["totals"].items():
                    c[k].update(t)
                for z in g["moves"]:
                    m = memory[z["arm"]]
                    r = receipt(z)
                    if r["certificate"]:
                        continue
                    p = r["proof131"]
                    m["searched"] += 1
                    m["after_sum"] += p["memory_after"]
                    m["before_sum"] += p["memory_before"]
                    m["peak"] = max(m["peak"], p["memory_after"])
                    m["full"] += p["memory_after"] >= 4096
                    aliases = r.get("proof133", r.get("proof132", {})).get("aliases", 0)
                    m["alias_sum"] += aliases
                    m["alias_peak"] = max(m["alias_peak"], aliases)
                    if "proof133" in r:
                        pp = r["proof133"]["prune"]
                        m["pre_prune"] += pp["before"]
                        m["removed"] += len(pp["removed"])
                        m["prune_calls"] += 1
            score = sum(g["score"] for g in gs) / 2
            scores.append(score)
            family = "O4_" + "_".join(map(str, h))
            if [a, b] in plan["primary"]:
                credit_rows.append(
                    dict(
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
                )
            x, y = gs[0]["moves"], gs[1]["moves"]
            counts["families"] += 1
            same = [z["best"] for z in x] == [z["best"] for z in y]
            counts["same_complete_history"] += same
            for i, (z, t) in enumerate(zip(x, y)):
                assert z["arm"] != t["arm"]
                zz, tt = (z, t) if z["arm"] == a else (t, z)
                counts["aligned_roots"] += 1
                counts["aligned_a_rows"] += zz["rows"]
                counts["aligned_b_rows"] += tt["rows"]
                if (a, b) in (("P", "M"), ("Z", "S")):
                    assert parity(zz, tt), (a, b, h, i)
                    counts["strict_parity"] += 1
                if zz["rows"] != tt["rows"] and len(witness) < 8:
                    witness.append(
                        dict(
                            h=list(h) + [q["best"] for q in x[:i]],
                            rows=[zz["rows"], tt["rows"]],
                            moves=[zz["best"], tt["best"]],
                            proof133=receipt(zz).get("proof133"),
                        )
                    )
                if z["best"] != t["best"]:
                    counts["divergent_first_moves"] += 1
                    break
            if (a, b) in (("P", "M"), ("Z", "S")):
                assert same and len(x) == len(y)
        rng = random.Random(133)
        bs = sorted(
            sum(rng.choice(scores) for _ in scores) / len(scores) for _ in range(3000)
        )
        out[a + "__" + b] = dict(
            counts=counts,
            memory=memory,
            scores=scores,
            descriptive_bootstrap95=[bs[75], bs[2924]],
            witnesses=witness,
            raw_sha=sha(f),
        )
    z = dict(
        contrasts=out,
        credit_rows=credit_rows,
        scope="paired opening family blocks; exact pruning parity excluding timing/memory bookkeeping; secondary contrasts not credited",
    )
    write(D / f"AUDIT_{split.upper()}133.json", z)
    print(
        json.dumps(
            {k: dict(counts=v["counts"], memory=v["memory"]) for k, v in out.items()},
            indent=2,
        ),
        flush=True,
    )
    return z


if __name__ == "__main__":
    audit(sys.argv[1])
