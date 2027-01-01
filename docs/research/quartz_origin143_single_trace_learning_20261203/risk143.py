from checkpoint143 import *
from metrics143 import load
from collections import defaultdict
from statistics import mean

P = read(D / "PLAN143.json")


def labels(r):
    d = {z["index"]: z["values"] for z in r["decision143"]}
    assert d
    return d


def expected(r, t, p):
    return next(
        (
            z
            for z in r["B"]["meta140"]
            if z["at"] == t and z["risk143"] is not None and z["risk143"]["price"] <= p
        ),
        None,
    )


def candidate(rs, t, p, actual=False):
    stops = save = 0
    ds = []
    bad = 0
    maxd = 0.0
    for r in rs:
        b = r["B"]
        d = labels(r)
        z = expected(r, t, p)
        i = b["best_index"]
        j = r["legal_debug"].index(z["best_debug"]) if z else i
        if actual:
            v = r["extra"]["V"]
            assert (v["stop"] == "risk_halt") == bool(z)
            assert v["best_index"] == j
            if z:
                assert v["evals"] == z["evals"] and v["visits"] == z["at"]
            else:
                assert v["evals"] == b["evals"]
        dif = [x - y for x, y in zip(d[i], d[j])]
        ds.append(mean(dif))
        maxd = max(maxd, max(dif))
        if z:
            stops += 1
            save += b["evals"] - z["evals"]
            bad += max(dif) > 0.1 + 1e-9
    return dict(
        slot=t,
        price=p,
        stops=stops,
        saved=save,
        mean_degrade=mean(ds),
        worst=maxd,
        violations=bad,
        eligible=stops >= 4 and save > 0 and bad == 0 and mean(ds) <= 0.02 + 1e-9,
    )


def groups(sp):
    rs, m = load(sp)
    assert len(rs) == 23 * 24 and all(z["status"] == "PASS" for z in m["results"])
    by = defaultdict(list)
    for r in rs:
        by[r["lane"]].append(r)
    return by


def fit():
    out = {}
    for l, rs in groups("calibration").items():
        opts = [candidate(rs, t, p) for t in P["risk_slots"] for p in P["risk_prices"]]
        good = [z for z in opts if z["eligible"]]
        ch = (
            max(good, key=lambda z: (z["saved"], -z["price"], -z["slot"]))
            if good
            else None
        )
        out[l] = dict(choice=ch, candidates=opts)
    write(
        D / "FIT143.json",
        dict(
            native=out,
            source=sha(D / "RUN_CALIBRATION143.json"),
            scope="fit-only sealed before actual acceptance; empirical price proxy",
        ),
    )
    print("FIT", [(l, z["choice"]) for l, z in out.items() if z["choice"]], flush=True)


def accept():
    f = read(D / "FIT143.json")
    out = {}
    for l, rs in groups("acceptance").items():
        ch = f["native"][l]["choice"]
        a = candidate(rs, ch["slot"], ch["price"], True) if ch else None
        q = a if a and a["eligible"] else None
        out[l] = dict(
            choice=q,
            fit=ch,
            acceptance=a,
            zero_event_upper=1 - 0.05 ** (1 / len(rs))
            if a and a["violations"] == 0
            else None,
        )
    write(
        D / "STOP143.json",
        dict(
            native=out,
            fit_sha=sha(D / "FIT143.json"),
            source=sha(D / "RUN_ACCEPTANCE143.json"),
            scope="no refit; acceptance before test. Zero event bound assumes iid representative roots, unconditional event risk only; not conditional among stopped.",
        ),
    )
    print(
        "ACCEPT", [(l, z["choice"]) for l, z in out.items() if z["choice"]], flush=True
    )


if __name__ == "__main__":
    fit() if sys.argv[1] == "fit" else accept()
