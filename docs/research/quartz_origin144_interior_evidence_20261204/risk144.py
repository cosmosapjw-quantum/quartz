from checkpoint144 import *
from metrics144 import load
from collections import defaultdict
from statistics import mean

P = read(D / "PLAN144.json")


def expected(r, t, p, e):
    return next(
        (
            z
            for z in r["B"]["meta140"]
            if z["at"] == t
            and z["risk143"]
            and z["risk143"]["price"] <= p
            and z["risk143"]["risk"] <= e
        ),
        None,
    )


def candidate(rs, t, p, e, actual=False):
    stops = save = inform = bad = 0
    ds = []
    maxd = 0.0
    for r in rs:
        b = r["B"]
        d = {z["index"]: z["values"] for z in r["decision143"]}
        z = expected(r, t, p, e)
        i = b["best_index"]
        j = r["legal_debug"].index(z["best_debug"]) if z else i
        if actual:
            v = r["extra"]["V"]
            assert (v["stop"] == "risk_halt") == bool(z) and v["best_index"] == j
            assert v["evals"] == (z["evals"] if z else b["evals"])
        dif = [x - y for x, y in zip(d[i], d[j])]
        ds.append(mean(dif))
        maxd = max(maxd, max(dif))
        if z:
            stops += 1
            save += b["evals"] - z["evals"]
            bad += max(dif) > 0.1 + 1e-9
            inform += (
                max(
                    max(v[k] for v in d.values()) - min(v[k] for v in d.values())
                    for k in (0, 1)
                )
                > 0.1
            )
    return dict(
        slot=t,
        price=p,
        eps=e,
        stops=stops,
        saved=save,
        informative=inform,
        mean_degrade=mean(ds),
        worst=maxd,
        violations=bad,
        eligible=inform >= 4 and save > 0 and bad == 0 and mean(ds) <= 0.02 + 1e-9,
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
        opts = [
            candidate(rs, t, p, e)
            for t in P["risk_slots"]
            for p in P["risk_prices"]
            for e in P["risk_eps"]
        ]
        good = [z for z in opts if z["eligible"]]
        ch = (
            max(good, key=lambda z: (z["saved"], -z["eps"], -z["price"], -z["slot"]))
            if good
            else None
        )
        out[l] = dict(choice=ch, candidates=opts)
    write(
        D / "FIT144.json",
        dict(
            native=out,
            source=sha(D / "RUN_CALIBRATION144.json"),
            scope="fit only; require informative stops, absolute risk and price",
        ),
    )
    print("FIT", [(l, z["choice"]) for l, z in out.items() if z["choice"]], flush=True)


def accept():
    f = read(D / "FIT144.json")
    out = {}
    for l, rs in groups("acceptance").items():
        ch = f["native"][l]["choice"]
        a = candidate(rs, ch["slot"], ch["price"], ch["eps"], True) if ch else None
        out[l] = dict(choice=a if a and a["eligible"] else None, fit=ch, acceptance=a)
    write(
        D / "STOP144.json",
        dict(
            native=out,
            fit_sha=sha(D / "FIT144.json"),
            source=sha(D / "RUN_ACCEPTANCE144.json"),
            scope="frozen actual independent acceptance; not statistical population guarantee",
        ),
    )
    print(
        "ACCEPT", [(l, z["choice"]) for l, z in out.items() if z["choice"]], flush=True
    )


if __name__ == "__main__":
    fit() if sys.argv[1] == "fit" else accept()
