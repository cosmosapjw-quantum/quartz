from checkpoint125 import *
import experiment125 as ex, panel125 as p
import collections as C


def run():
    out = {}
    for split in ("causaldev", "causaltest"):
        by = {}
        for a in "EFH":
            c = C.Counter()
            for r in p.load(split):
                z, w = r["arms"][a], r["arms"]["W"]
                c.update(
                    roots=1,
                    changed=z["best"] != w["best"],
                    visits_saved=w["it"] - z["it"],
                    nn_saved=w["rows"] - z["rows"],
                    queries_saved=p.queries(w) - p.queries(z),
                )
                t = (ex.receipt(z) or {}).get("prefix125") or {}
                c["certified"] += t.get("certified", False)
                c["early_with_paid_savings"] += bool(
                    t.get("certified") and z["rows"] < w["rows"]
                )
                if a in "EF":
                    assert z["best"] == w["best"] and p.semproof(z) == p.semproof(w)
            by[a] = dict(c)
        out[split] = by
    mirrors = {}
    for split, m, pair in [
        ("arena", "X1", "E__W"),
        ("arena", "X1", "F__E"),
        ("transfer", "A1_11331", "F__W"),
        ("transfer", "C3L_11331", "F__W"),
    ]:
        f = RUN / split / ((m + "_" if split == "transfer" else "") + pair + ".jsonl")
        groups = C.defaultdict(dict)
        for g in map(json.loads, f.open()):
            groups[g["opening_id"]][g["x_black"]] = g
        ct = C.Counter()
        for v in groups.values():
            a, b = v[True], v[False]
            assert a["x_score"] == 1 - b["x_score"] and len(a["moves"]) == len(
                b["moves"]
            )
            for z, w in zip(a["moves"], b["moves"]):
                z, w = (z, w) if z["side"] == "X" else (w, z)
                assert (
                    z["best"] == w["best"]
                    and z["rows"] <= w["rows"]
                    and z["it"] <= w["it"]
                    and p.semproof(z) == p.semproof(w)
                )
                ex.prefix(z, w)
                ct.update(
                    moves=1,
                    nn_saved=w["rows"] - z["rows"],
                    visits_saved=w["it"] - z["it"],
                    base_nn=w["rows"],
                    base_visits=w["it"],
                    same_proof=1,
                )
                ct["positive_paid_saving"] += z["rows"] < w["rows"]
        mirrors[m + "_" + pair] = dict(
            families=len(groups), counts=dict(ct), sha=sha(f)
        )
    out["mirrors"] = mirrors
    out["scope"] = (
        "actual deterministic matched path and paid suffix comparisons; H uncertified, comparisons with X not semantic aliases"
    )
    write(D / "DIAGNOSTICS125.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(run()), flush=True)
