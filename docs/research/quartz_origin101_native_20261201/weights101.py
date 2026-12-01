"""Apply locked Origin101 family evidence once, without neural coefficient refit."""
from paths101 import *
import copy, math, statistics as st
from weights100 import bank, proposal, step

NN_ARMS = ["COMPACT_GEOM", "PAID_PRIOR", "PC_ADD", "PC_JOINT"]
RAP_ARMS = ["D100", "H50", "D50", "BROAD4"]

def key(r):
    return json.dumps(r["family"], sort_keys=True, separators=(",", ":"))

def rows(a, arm, n):
    z = {key(r): r for r in a["arms"][arm]["per_family"]}
    assert len(z) == n
    return z

def contrast(a, x, y, n):
    p, q = rows(a, x, n), rows(a, y, n)
    assert set(p) == set(q)
    vals = [p[f]["net"] - q[f]["net"] for f in sorted(p)]
    return dict(families=n, mean=st.mean(vals), family_values=vals,
                contrast=[x, y], scope="matched frozen phenotype association")

def main_update(s, a, eid):
    nn, rp = a["lanes"]["NN"], a["lanes"]["RAPFI"]
    before = copy.deepcopy(s["masses"])
    credits = {}
    for t, x, y in [("PAID_ALL", "PAID_PRIOR", "COMPACT_GEOM"),
                    ("PREDCODING", "PC_ADD", "PAID_PRIOR"),
                    ("INTERACTION", "PC_JOINT", "PC_ADD")]:
        credits[t] = contrast(nn, x, y, 16)
    credits["GUARD_REUSE"] = contrast(rp, "H50", "D50", 16)
    for t, z in credits.items():
        s["masses"][t] *= math.exp(step(z["mean"], z["families"]))
    np = {a: s["nn100_proposal"]["masses"][a] for a in NN_ARMS}
    ns = {a: contrast(nn, a, "COMPACT_GEOM", 16) for a in NN_ARMS}
    s["nn101_proposal"] = proposal(np, ns, eid)
    inherited = s["rapfi100_proposal"]["masses"]
    rp0 = {a: inherited["D100" if a == "H50" else a] for a in RAP_ARMS}
    rs = {a: contrast(rp, a, "D100", 16) for a in RAP_ARMS}
    s["rapfi101_proposal"] = proposal(rp0, rs, eid)
    s["rapfi101_proposal"]["prior_mapping"] = "Inherited active100masses; H50 <- D100; conditional four-arm proposal."
    s["evidence"].append(dict(id=eid, credits=credits, before=before,
        after=copy.deepcopy(s["masses"]),
        scope="One fresh family evidence source; proposal/operator projections do not multiply likelihoods."))
    return credits

def multi_update(s, a, eid):
    out = {}
    for lane, z in a["lanes"].items():
        inherited = s["multigame100_proposal"]["lanes"][lane]["masses"]
        prior = {arm: inherited["D100" if arm == "H50" else arm] for arm in RAP_ARMS}
        sig = {}
        assert len(z["arms"]["D100"]["families"]) == 8
        for arm in RAP_ARMS:
            if arm == "D100":
                lo = hi = 0.
            else:
                paired = z["contrasts"][arm + "-D100"]["families"]
                assert len(paired) == 8
                lo = st.mean(r["utility_delta_bounds"][0] for r in paired)
                hi = st.mean(r["utility_delta_bounds"][1] for r in paired)
            assert lo <= hi + 1e-12
            value = lo if lo > 0 else hi if hi < 0 else 0.
            sig[arm] = dict(mean=value, families=8, mean_interval=[lo, hi],
                contrast=[arm, "D100"], censor_included=True,
                signal_rule="closest endpoint to zero, or zero if unresolved sign")
        out[lane] = proposal(prior, sig, eid)
    s["multigame101_proposal"] = dict(evidence=eid, lanes=out,
        scope="Separate game/size/evaluator; all8families; no pooled gene update or independent twin credit.")
    s["evidence"].append(dict(id=eid, credits={}, before=copy.deepcopy(s["masses"]),
        after=copy.deepcopy(s["masses"]), lane_signals={l:z["signals"] for l,z in out.items()},
        scope="Game-specific exploration proposals only."))
    return out

def main():
    wp = D / "MATHHARNESS101.json"
    s = read(wp)
    assert s["history"][-1]["stage"] == "101:C06"
    a, m = read(D / "MAIN_ANALYSIS101.json"), read(D / "MULTIAUDIT101.json")
    lock, ml = read(D / "ARENA_LOCK101.json"), read(D / "MULTILOCK101.json")
    assert lock["counts"]["games"] == 792 and m["total_games"] == 504
    for f in lock["files"]:
        assert sha(RUN / f["file"]) == f["sha256"]
    eid = "101:fresh_main:" + sha(D / "ARENA_LOCK101.json")
    mid = "101:fresh_multi:" + sha(D / "MULTILOCK101.json")
    ids = [x if isinstance(x,str) else x["id"] for x in s["origin101_updates"]]
    assert eid not in ids and mid not in ids
    prior = copy.deepcopy(s)
    prior_sha = sha(wp)
    credits = main_update(s, a, eid)
    multi_update(s, m, mid)
    s["origin101_updates"] += [eid, mid]
    s["bank"] = bank(s["masses"])
    result = dict(plan=sha(D / "WEIGHT_UPDATE_PLAN101.md"), code=sha(Path(__file__)),
        inputs={f:sha(D/f) for f in ["MAIN_ANALYSIS101.json", "MULTIAUDIT101.json",
                                     "ARENA_LOCK101.json", "MULTILOCK101.json"]},
        prior_weights_sha256=prior_sha, new_evidence=[eid,mid],
        operator_credits=credits, old_bank=prior["bank"], new_bank=s["bank"],
        nn=s["nn101_proposal"], rapfi=s["rapfi101_proposal"],
        multigame=s["multigame101_proposal"],
        model_unchanged=sha(P100 / "NN_MODELS100.json"),
        scope="Fresh evidence assimilated once; no inference refit or default promotion.")
    assert sum(s["bank"].values()) == 16384 and set(s["bank"]) == set(prior["bank"])
    tmp = wp.with_suffix(".json.tmp")
    write(tmp, s)
    tmp.replace(wp)
    write(D / "WEIGHT_UPDATE101.json", result)
    print("WEIGHT_UPDATE101", s["bank"], flush=True)

if __name__ == "__main__":
    main()
