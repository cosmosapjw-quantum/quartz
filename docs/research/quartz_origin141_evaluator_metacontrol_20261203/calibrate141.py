from checkpoint141 import *
from metrics141 import load, check140
from collections import defaultdict
from statistics import mean

P = read(D / "PLAN141.json")


def labels(r):
    d = {v["index"]: v["values"] for v in r["decision141"]}
    assert len(d) == len(r["decision141"]) and d
    for v in d.values():
        assert len(v) == 2 and all(-1.000001 <= x <= 1.000001 for x in v)
    return d


def ix(q, r):
    return r["legal_debug"].index(q["best_debug"])


def pick(r, t, share):
    return next(
        (z for z in r["B"]["meta140"] if z["at"] == t and z["share"] >= share), None
    )


def candidate(rs, t, s):
    n = save = 0
    degrade = []
    worst = []
    base = []
    halt = []
    for r in rs:
        d = labels(r)
        b = r["B"]
        i = b["best_index"]
        z = pick(r, t, s)
        j = ix(z, r) if z else i
        assert i in d and j in d
        dif = [x - y for x, y in zip(d[i], d[j])]
        degrade.append(mean(dif))
        base.append(mean(max(v[k] for v in d.values()) - d[i][k] for k in (0, 1)))
        halt.append(mean(max(v[k] for v in d.values()) - d[j][k] for k in (0, 1)))
        if z:
            n += 1
            save += b["evals"] - z["evals"]
            worst.append(max(dif))
    return dict(
        slot=t,
        share=s,
        stops=n,
        saved=save,
        mean_degradation=mean(degrade),
        worst_stopped=max(worst, default=0.0),
        mean_base_loss=mean(base),
        mean_halt_loss=mean(halt),
        eligible=n >= P["min_stops"]
        and save > 0
        and mean(degrade) <= 0.02 + 1e-9
        and max(worst, default=0.0) <= 0.1 + 1e-9,
    )


def compute(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["lane"]].append(r)
    out = {}
    for l, rs in by.items():
        assert len(rs) == 24 and len({r["eval_identity"] for r in rs}) == 1
        opts = [candidate(rs, t, s) for t in P["stop_slots"] for s in P["stop_shares"]]
        good = [z for z in opts if z["eligible"]]
        q = (
            max(
                good,
                key=lambda z: (
                    z["saved"],
                    -z["mean_degradation"],
                    z["share"],
                    -z["slot"],
                ),
            )
            if good
            else None
        )
        out[l] = dict(choice=q, candidates=opts, evaluator=rs[0]["eval_identity"])
    return out


if __name__ == "__main__":
    out = {}
    for sp, k in (("calibration", "native"), ("cal_small", "small")):
        rows, m = load(sp)
        assert len(rows) == 23 * 24 and all(v["status"] == "PASS" for v in m["results"])
        out[k] = compute(rows)
        out[k + "_source"] = sha(D / f"RUN_{sp.upper()}141.json")
        print(
            k,
            "gates",
            [(l, z["choice"]) for l, z in out[k].items() if z["choice"]],
            flush=True,
        )
    write(D / "STOP141.json", out)
