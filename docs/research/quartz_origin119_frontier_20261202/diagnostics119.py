from checkpoint119 import *
import tail119 as tail, experiment119 as ex
from math119 import Frontier
import collections as C


def run():
    out = {}
    for split in ("causaldev", "causaltest"):
        by = {}
        for r in tail.load(split):
            a = sum(1 << i for i in r["opening"]["moves"][::2])
            b = sum(1 << i for i in r["opening"]["moves"][1::2])
            for k in "GDJ":
                z = r["arms"][k]
                d = ex.decision(z)
                if not d:
                    continue
                c = by.setdefault(k, C.Counter())
                inc = d["incumbent119"]
                legal = d["base"]["legal"]
                arms = d["base"]["arms"]
                pre = [
                    [-1, 1] if v["exact"] is None else [int(v["exact"])] * 2
                    for v in arms
                ] + [[-1, 1]] * (legal - len(arms))
                post = [x.copy() for x in pre]
                ordered = []
                for p in d["proofs"]:
                    post[p["index"]] = p["interval119"]
                    ts = p["slices119"]
                    ordered.extend((s["ordinal"], p["index"]) for s in ts)
                    c.update(
                        branches=1,
                        queries=p["work"]["queries"],
                        slices=len(ts),
                        resumes=max(0, len(ts) - 1),
                        exact=int(p["value"] is not None),
                        incumbent_refuted=int(p["index"] == inc and p["value"] == -1),
                        challenger_verified=int(p["index"] != inc and p["value"] == 1),
                    )
                    if len(ts) > 1:
                        t = Frontier(b, a | 1 << p["move_idx"])
                        all_same = True
                        first = ts[0]["goal"]
                        for j, s in enumerate(ts):
                            all_same = all_same and s["goal"] == first
                            t.run(s["goal"], s["budget"])
                            if j:
                                c["resumed_prior_queries"] += s["before"]
                                c["goal_switches"] += s["goal"] != ts[j - 1]["goal"]
                                if all_same:
                                    x = Frontier(b, a | 1 << p["move_idx"])
                                    x.run(first, s["before"] + s["budget"])
                                    assert (
                                        x.trace == t.trace and x.result() == t.result()
                                    )
                                    c["counterfactual_fixed_goal_repeat_queries"] += s[
                                        "before"
                                    ]
                        if (
                            p["value"] is not None
                            and ts[0]["interval"][0] != ts[0]["interval"][1]
                        ):
                            c["exact_after_first_slice"] += 1
                order = [i for _, i in sorted(ordered)]
                c["branch_switches"] += sum(i != j for i, j in zip(order, order[1:]))
                final = ex.receipt(z)["recommended_idx"]

                def regret(xs, i):
                    return max(
                        0,
                        max((u for j, (l, u) in enumerate(xs) if j != i), default=-1)
                        - xs[i][0],
                    )

                c.update(
                    roots=1,
                    incumbent_regret_before=regret(pre, inc),
                    incumbent_regret_after=regret(post, inc),
                    final_regret_after=regret(post, final),
                    strict_bound_eliminations=sum(
                        x[1] < max(y[0] for y in post)
                        and w[1] >= max(y[0] for y in pre)
                        for x, w in zip(post, pre)
                    ),
                    move_changed=int(z["best"] != r["arms"]["P"]["best"]),
                )
        out[split] = {k: dict(v) for k, v in by.items()}
    out["scope"] = (
        "actual retained slices and exact root interval bounds; fixed-goal restart duplicates are a reference counterfactual, not measured CPU savings; cross-goal prefix work not counted as equivalent savings"
    )
    write(D / "DIAGNOSTICS119.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(run()), flush=True)
