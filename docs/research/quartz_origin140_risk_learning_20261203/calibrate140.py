from checkpoint140 import *
from metrics140 import load, check140
from collections import defaultdict
import statistics as st

P = read(D / "PLAN140.json")


def quantile(a, q):
    return sorted(a)[min(len(a) - 1, max(0, math.ceil(q * len(a)) - 1))] if a else 2.0


def pick_prefix(b, slot, share):
    return next(
        (z for z in b["meta140"] if z["at"] == slot and z["share"] >= share), None
    )


def main():
    rs, man = load("calibration")
    assert len(rs) == 23 * 24 and all(x["status"] == "PASS" for x in man["results"])
    by = defaultdict(list)
    for r in rs:
        b, ref = r["B"], r["reference"]
        check140(b)
        check140(ref)
        assert b["legal_debug"] == ref["legal_debug"]
        by[r["lane"]].append(r)
    stop = {}
    ep = {}
    for l, rows in sorted(by.items()):
        errs = []
        pairs = 0
        for r in rows:
            a = [
                abs(x - y)
                for x, y in zip(r["B"]["q_est"], r["reference"]["q_est"])
                if x is not None and y is not None
            ]
            if a:
                errs.append(max(a))
                pairs += len(a)
        ep[l] = dict(
            epsilon=quantile(errs, P["epsilon_quantile"]),
            roots=len(errs),
            shared_visited=pairs,
            scope="same-seed B64/B128 finite proxy max discrepancy; no simultaneous true-value coverage",
        )
        opts = []
        base = sum(r["B"]["best_debug"] != r["reference"]["best_debug"] for r in rows)
        for t in P["stop_slots"]:
            for share in P["stop_shares"]:
                n = save = miss = 0
                for r in rows:
                    b, ref = r["B"], r["reference"]
                    z = pick_prefix(b, t, share)
                    if z is None:
                        miss += b["best_debug"] != ref["best_debug"]
                    else:
                        n += 1
                        save += b["evals"] - z["evals"]
                        miss += z["best_debug"] != ref["best_debug"]
                opts.append(
                    dict(
                        slot=t,
                        share=share,
                        stops=n,
                        saved=save,
                        miss=miss,
                        base_miss=base,
                        eligible=n >= P["min_stops"] and save > 0 and miss <= base,
                    )
                )
        good = [z for z in opts if z["eligible"]]
        choice = (
            max(good, key=lambda z: (z["saved"], -z["miss"], z["share"], -z["slot"]))
            if good
            else None
        )
        stop[l] = dict(choice=choice, candidates=opts, base_miss=base, roots=len(rows))
    write(
        D / "EPS140.json",
        dict(lanes=ep, calibration_sha=sha(D / "RUN_CALIBRATION140.json")),
    )
    write(
        D / "STOP140.json",
        dict(
            lanes=stop,
            calibration_sha=sha(D / "RUN_CALIBRATION140.json"),
            scope="empirical prefix agreement to finite B128, not posterior calibration or exact halt; freeze before holdout",
        ),
    )
    print(
        "STOP", [(l, z["choice"]) for l, z in stop.items() if z["choice"]], flush=True
    )
    print(
        "EPS",
        [(l, round(z["epsilon"], 3), z["roots"]) for l, z in ep.items()],
        flush=True,
    )


if __name__ == "__main__":
    main()
