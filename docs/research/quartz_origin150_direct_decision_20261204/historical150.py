"""Family-conditioned historical tried-proposal net-proxy model, chronological fit."""

from checkpoint150 import *
import statistics as st, collections as C

PRICE = 0.02


def family(l):
    return (
        "gomoku"
        if l.startswith(("gomoku", "rapfi"))
        else "go"
        if l.startswith("go")
        else "chess"
        if l.startswith("chess")
        else l
    )


def feature(z):
    a = z["proposed"]
    s = z["slope"]
    dn = z["dnorm"]
    b = z["budget"]
    assert a > 0 and s > 0
    return [
        math.log10(max(s * a, 1e-12)),
        math.log10(max(dn, 1e-12)),
        math.log10(max(b, 1e-12)),
        a,
    ]


def bin_key(z):
    return str(math.floor(feature(z)[0]))


def score(z):
    # Previous logs measure total step CPU, not the marginal trial alone.
    g = max(0.0, z["inner_before"] - z["inner_after"]) if z["trials"][0][4] else 0.0
    return g - PRICE * z["step_cpu_ns"] * 1e-9


def trajectory(z):
    return z["lane"], z["seed"]


def aggregate(rows, fn):
    a = C.defaultdict(list)
    for r in rows:
        a[trajectory(r)].append(fn(r))
    return [st.mean(v) for v in a.values()]


def lookup(model, lane, z):
    k = family(lane) + ":" + bin_key(z)
    r = model["bins"].get(k)
    x = feature(z)
    if r is None:
        return dict(
            key=k, support=False, estimate=None, lower=None, upper=None, skip=False
        )
    support = (
        r["fit_groups"] >= 2
        and r["cal_groups"] >= 2
        and all(l - 1e-10 <= v <= u + 1e-10 for v, l, u in zip(x, r["min"], r["max"]))
    )
    return dict(
        key=k,
        support=support,
        estimate=r["estimate"],
        lower=r["lower"],
        upper=r["upper"],
        skip=bool(support and r["upper"] < 0.0),
    )


def train():
    h = read(D / "DRIFT150.json")["historical_trials"]
    rows = {}
    for c in ("148", "149"):
        path = Path(h[c]["path"])
        assert sha(path) == h[c]["sha"]
        rows[c] = [
            z for z in map(json.loads, path.open()) if z["arm"] == "K" and z["trials"]
        ]
    assert len(rows["148"]) == 555 and len(rows["149"]) == 736
    glob = st.mean(aggregate(rows["148"], score))
    bins = {}
    cv = []
    by = C.defaultdict(list)
    for z in rows["148"]:
        by[family(z["lane"]) + ":" + bin_key(z)].append(z)
    for k, rs in by.items():
        v = aggregate(rs, score)
        est = (sum(v) + 4 * glob) / (len(v) + 4)
        rr = [z for z in rows["149"] if family(z["lane"]) + ":" + bin_key(z) == k]
        res = aggregate(rr, lambda z: score(z) - est)
        xs = [feature(z) for z in rs]
        mins = list(map(min, zip(*xs)))
        maxs = list(map(max, zip(*xs)))
        bins[k] = dict(
            estimate=est,
            fit_groups=len(v),
            cal_groups=len(res),
            lower=est + min(res) if res else None,
            upper=est + max(res) if res else None,
            min=mins,
            max=maxs,
            fit_n=len(rs),
            cal_n=len(rr),
        )
        if not res:
            bins[k]["lower"] = -1.0
            bins[k]["upper"] = 1.0
    model = dict(bins=bins, global_mean=glob, price=PRICE)
    for z in rows["149"]:
        g = lookup(model, z["lane"], z)
        cv.append(
            dict(
                lane=z["lane"],
                seed=z["seed"],
                step=z["step"],
                score=score(z),
                accepted=z["trials"][0][4],
                **g,
            )
        )
    out = dict(
        sources=h,
        model=model,
        chronological=dict(
            fit=len(rows["148"]),
            cal=len(rows["149"]),
            support=sum(z["support"] for z in cv),
            skip=sum(z["skip"] for z in cv),
            skip_accepted=sum(z["skip"] and z["accepted"] for z in cv),
            skip_positive_proxy=sum(z["skip"] and z["score"] > 0 for z in cv),
        ),
        calibration=cv,
        scope="empirical trajectory-group residual range from 149 after 148 fit; no confidence guarantee; H2 skips only negative upper within support. Old total CPU proxy not marginal trial price. No outer data.",
    )
    write(D / "HISTORY150.json", out)
    print("HISTORY150", out["chronological"], "bins", len(bins), flush=True)


if __name__ == "__main__":
    train()
