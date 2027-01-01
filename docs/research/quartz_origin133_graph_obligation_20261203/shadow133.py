from checkpoint133 import *
import collections as C, math
import numpy as np
from scipy.optimize import nnls


def fit_cost(rows, train, test):
    def feature(r):
        w = r["work"]
        return [
            1.0,
            r["paid"],
            r["seed_count"] / 64.0,
            (w["classification_window_visits"] + w["e5_window_visits"]) / 88.0,
            w["table_nodes124"] / 8.0,
        ]

    def pack(fs):
        rr = [r for r in rows if r["family"] in fs]
        c = C.Counter(r["family"] for r in rr)
        wt = np.array([1 / c[r["family"]] for r in rr])
        return (
            rr,
            np.array([feature(r) for r in rr]),
            np.array([r["probe_ns"] / 1000 for r in rr]),
            wt,
        )

    tr, x, y, w = pack(train)
    te, a, b, v = pack(test)
    if len(set(r["family"] for r in tr)) < 3 or len(set(r["family"] for r in te)) < 3:
        return dict(
            skill=False, scope="insufficient distinct families for cost regression"
        )
    p, _ = nnls(x * np.sqrt(w)[:, None], y * np.sqrt(w))
    mean = float(np.average(y, weights=w))
    mae = lambda q: float(np.average(np.abs(q - b), weights=v))
    out = dict(
        features=[
            "intercept",
            "fresh queries",
            "seed entries/64",
            "classification+E5 window visits/88",
            "table nodes/8",
        ],
        coefficients_us=p.tolist(),
        train_jobs=len(tr),
        test_jobs=len(te),
        train_families=len(set(r["family"] for r in tr)),
        test_families=len(set(r["family"] for r in te)),
        mean_train_us=mean,
        test_mae_us=mae(a @ p),
        null_mae_us=mae(mean),
        scope="post-work wall time reconstruction, not CPU or pre-purchase prediction; shared host; no deployed learned policy",
    )
    out["skill"] = out["test_mae_us"] < out["null_mae_us"]
    return out


def analyze():
    p = read(D / "PLAN133.json")
    rows = []
    pairs = []
    ct = C.Counter()
    totals = {a: C.Counter() for a in ("C", "W", "L")}
    source = RUN / "shadow_shadow.jsonl"
    ggs = [json.loads(l) for l in source.open()]
    assert len(ggs) == len(p["panels"]["shadow"])
    fs = {x["opening_id"] for x in p["panels"]["shadow"]}
    assert {g["family"] for g in ggs} == fs
    for g in ggs:
        h = g["start"].copy()
        for z in g["moves"]:
            r = z["meta"]["resident128"]
            for q in r.get("proof133", {}).get("acquisitions", []):
                cr, wr, lr = q["shadow"]
                ct["prefixes"] += 1
                assert cr["skipped"] == wr["skipped"] == lr["skipped"]
                if cr["skipped"]:
                    ct["skipped"] += 1
                    continue
                ct["admitted"] += 1
                for rr in (wr, lr):
                    assert all(
                        rr[k] == cr[k]
                        for k in (
                            "root_index",
                            "root_goal",
                            "need",
                            "headroom",
                            "path",
                            "before",
                        )
                    )
                ct["cw_same_trace"] += cr["trace"] == wr["trace"]
                ct["cw_same_result"] += cr["after"] == wr["after"]
                ct["lw_same_result"] += lr["after"] == wr["after"]
                ct["pivot_count"] += lr["pivot"]
                ct["leaf_distinct"] += lr["target"] != wr["target"]
                ct["seed_hits"] += sum(
                    k in (1, 2, 3) for rr in (wr, lr) for k in rr["kinds"]
                )
                for a, rr in zip(("C", "W", "L"), (cr, wr, lr)):
                    rows.append(dict(family=g["family"], h=h.copy(), **rr))
                    t = totals[a]
                    t["jobs"] += 1
                    for k in (
                        "paid",
                        "logical",
                        "planner_ns",
                        "probe_ns",
                        "regret_gain",
                        "width_gain",
                    ):
                        t[k] += rr[k]
                    t["exact"] += rr["result"][0] == rr["result"][1]
                    t["partial"] += rr["result"][0] != rr["result"][1] and rr[
                        "result"
                    ] != [-1, 1]
                    for k, n in C.Counter(rr["kinds"]).items():
                        t["kind" + str(k)] += n
                pairs.append(
                    dict(
                        family=g["family"],
                        h=h.copy(),
                        at=q["at"],
                        C=[cr["paid"], cr["regret_gain"], cr["width_gain"]],
                        W=[wr["paid"], wr["regret_gain"], wr["width_gain"]],
                        L=[lr["paid"], lr["regret_gain"], lr["width_gain"]],
                        pivot=lr["pivot"],
                    )
                )
            h.append(z["best"])
    order = [x["opening_id"] for x in p["panels"]["shadow"]]
    model = fit_cost(rows, set(order[:6]), set(order[6:]))
    write(
        D / "SHADOW133.json",
        dict(
            families=len(fs),
            **ct,
            totals=totals,
            cost_model=model,
            pairs=pairs,
            source_sha=sha(source),
            scope="actual common prefix, no sidecar mutation; paired proof-only outputs not full game counterfactuals",
        ),
    )
    print(
        json.dumps(dict(counts=ct, totals=totals, cost_model=model), indent=2),
        flush=True,
    )


if __name__ == "__main__":
    analyze()
