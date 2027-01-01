from checkpoint120 import *
import tail120 as tail, experiment120 as ex
from math120 import Obligation
import collections as C


def run():
    out = {}
    for split in ("causaldev", "causaltest"):
        by = {}
        compar = C.Counter()
        for r in tail.load(split):
            a = sum(1 << i for i in r["opening"]["moves"][::2])
            b = sum(1 << i for i in r["opening"]["moves"][1::2])
            ds = {k: ex.decision(r["arms"][k]) for k in "NTA"}
            for k, d in ds.items():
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
                c["no_purchase"] += not d["proofs"]
                for p in d["proofs"]:
                    post[p["index"]] = p["interval119"]
                    ts = p["slices119"]
                    ordered.extend((s["ordinal"], p["index"], s["goal"]) for s in ts)
                    c.update(
                        branches=1,
                        queries=p["work"]["queries"],
                        slices=len(ts),
                        resumes=max(0, len(ts) - 1),
                        exact=int(p["value"] is not None),
                        incumbent_refuted=int(p["index"] == inc and p["value"] == -1),
                        challenger_verified=int(p["index"] != inc and p["value"] == 1),
                    )
                    for s in ts:
                        c["goal_" + str(s["goal"])] += 1
                        c["paid_goal_" + str(s["goal"])] += s["paid"]
                        c["infinite_after"] += sum(
                            x >= 1_000_000 for x in s["work_after120"]
                        )
                        if s["score120"] is not None:
                            c["scored_slices"] += 1
                            c["scored_slice_certificate"] += (
                                s["interval"][0] == s["interval"][1]
                            )
                            c["score_sum"] += s["score120"]
                o = sorted(ordered)
                c["branch_switches"] += sum(x[1] != y[1] for x, y in zip(o, o[1:]))
                c["goal_switches"] += sum(x[2] != y[2] for x, y in zip(o, o[1:]))
                final = ex.receipt(r["arms"][k])["recommended_idx"]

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
                    move_changed_vs_X=int(
                        r["arms"][k]["best"] != r["arms"]["X"]["best"]
                    ),
                )
            if ds["N"] and ds["T"]:
                x = {p["move_idx"]: p for p in ds["N"]["proofs"]}
                y = {p["move_idx"]: p for p in ds["T"]["proofs"]}
                for m in set(x) & set(y):
                    compar["matched_branches"] += 1
                    compar["different_trace"] += x[m]["trace120"] != y[m]["trace120"]
                    compar["different_bound"] += (
                        x[m]["interval119"] != y[m]["interval119"]
                    )
                compar["different_root_action"] += (
                    r["arms"]["N"]["best"] != r["arms"]["T"]["best"]
                )
        out[split] = dict(
            policies={k: dict(v) for k, v in by.items()}, N_T=dict(compar)
        )
    out["scope"] = (
        "actual paired proof paths and work obligation choices, robust root bound diagnostics; scores not calibrated proof success probabilities"
    )
    write(D / "DIAGNOSTICS120.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(run()), flush=True)
