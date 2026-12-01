"""Assimilate fresh canonical families once into exploration priorities."""
from paths102 import *
import copy
import math
import statistics as st
from weights100 import bank, proposal, step

NN = ["PAID_PRIOR", "CAL_PRIOR", "FIXED_ADD", "FIXED_FULL", "KG_ADD", "KG_FULL"]
EXT = ["D100", "H50", "IFULL100", "SEQ100"]

def key(row):
    return json.dumps(row["family"], sort_keys=True, separators=(",",":"))

def nn_signal(a, x, y):
    p = {key(r):r for r in a["arms"][x]["per_family"]}
    q = {key(r):r for r in a["arms"][y]["per_family"]}
    assert len(p) == 20 and set(p) == set(q)
    v = [p[f]["net"]-q[f]["net"] for f in sorted(p)]
    return dict(families=20, mean=st.mean(v), family_values=v, contrast=[x,y])

def rap_signal(a, x, y):
    if x == y:
        return dict(families=16,mean=0.,family_values=[0.]*16,contrast=[x,y])
    left = {key(r):r for r in a["arms"][x]}
    right = {key(r):r for r in a["arms"][y]}
    assert len(left) == 16 and set(left) == set(right)
    vals = [left[f]["utility"]-right[f]["utility"] for f in sorted(left)]
    return dict(families=16,mean=st.mean(vals),family_values=vals,contrast=[x,y])

def multi_signal(lane, arm):
    if arm == "D100":
        lo = hi = 0.
    else:
        left = {key(r):r for r in lane["arms"][arm]["families"]}
        right = {key(r):r for r in lane["arms"]["D100"]["families"]}
        assert len(left) == 8 and set(left) == set(right)
        lo = st.mean(left[f]["utility_low"]-right[f]["utility_high"] for f in sorted(left))
        hi = st.mean(left[f]["utility_high"]-right[f]["utility_low"] for f in sorted(left))
    assert lo <= hi+1e-12
    return dict(families=8,mean=lo if lo>0 else hi if hi<0 else 0.,
                mean_interval=[lo,hi],contrast=[arm,"D100"],censor_included=True,
                signal_rule="closest endpoint to zero; zero when interval straddles zero")


def main():
    wp = D/"MATHHARNESS102.json"
    s = read(wp)
    assert s["history"][-1]["stage"] == "102:C06"
    nn = read(D/"NN_ANALYSIS102.json")
    rap = read(D/"RAPFIAUDIT102.json")
    multi = read(D/"MULTIAUDIT102.json")
    assert nn["physical_totals"]["games"] == 936 and multi["total_games"] == 504
    locks = ["NN_LOCK102.json","RAPFILOCK102.json","MULTILOCK102.json"]
    ids = ["102:fresh_nn:"+sha(D/locks[0]),"102:fresh_rapfi:"+sha(D/locks[1]),
           "102:fresh_multi:"+sha(D/locks[2])]
    seen = [r if isinstance(r,str) else r["id"] for r in s["origin102_updates"]]
    assert len(seen) == len(set(seen)) and not set(ids) & set(seen)
    prior, before_sha = copy.deepcopy(s), sha(wp)
    a = nn["lanes"]["NN"]
    credits = {token:nn_signal(a,x,y) for token,x,y in [
        ("INFO_PAIR","FIXED_FULL","CAL_PRIOR"),
        ("PREDCODING","FIXED_ADD","CAL_PRIOR"),
        ("INTERACTION","FIXED_FULL","FIXED_ADD")]}
    before = copy.deepcopy(s["masses"])
    for token,z in credits.items():
        s["masses"][token] *= math.exp(step(z["mean"],z["families"]))
    old = s["nn101_proposal"]["masses"]
    mapping = dict(PAID_PRIOR="PAID_PRIOR",CAL_PRIOR="PAID_PRIOR",
                   FIXED_ADD="PC_ADD",KG_ADD="PC_ADD",FIXED_FULL="PC_JOINT",KG_FULL="PC_JOINT")
    s["nn102_proposal"] = proposal({a:old[mapping[a]] for a in NN},
                                 {x:nn_signal(a,x,"CAL_PRIOR") for x in NN},ids[0])
    s["nn102_proposal"]["prior_mapping"] = mapping
    s["evidence"].append(dict(id=ids[0],credits=credits,before=before,
        after=copy.deepcopy(s["masses"]),scope="Correlated exploration credits from one NN family dataset; not likelihood factors."))
    rc = rap_signal(rap,"SEQ100","IFULL100")
    before = copy.deepcopy(s["masses"])
    s["masses"]["SEQ_CERT"] *= math.exp(step(rc["mean"],rc["families"]))
    oldr = s["rapfi101_proposal"]["masses"]
    rp = {a:oldr["D100" if a in ("IFULL100","SEQ100") else a] for a in EXT}
    s["rapfi102_proposal"] = proposal(rp,{a:rap_signal(rap,a,"D100") for a in EXT},ids[1])
    s["evidence"].append(dict(id=ids[1],credits={"SEQ_CERT":rc},before=before,
        after=copy.deepcopy(s["masses"]),scope="Sixteen paired Rapfi families; interleaved full control."))
    lanes = {}
    for lane,z in multi["lanes"].items():
        assert len(z["arms"]["D100"]["families"]) == 8
        oldm = s["multigame101_proposal"]["lanes"][lane]["masses"]
        pri = {a:oldm["D100" if a in ("IFULL100","SEQ100") else a] for a in EXT}
        lanes[lane] = proposal(pri,{a:multi_signal(z,a) for a in EXT},ids[2])
    s["multigame102_proposal"] = dict(evidence=ids[2],lanes=lanes,
        scope="Separate game/size/evaluator proposals; Hex twins are not independent populations.")
    s["evidence"].append(dict(id=ids[2],credits={},before=copy.deepcopy(s["masses"]),
        after=copy.deepcopy(s["masses"]),lane_signals={l:z["signals"] for l,z in lanes.items()},
        scope="All eight families per lane, including unresolved censor bounds; no pooled operator credit."))
    s["origin102_updates"] += ids
    s["bank"] = bank(s["masses"])
    assert sum(s["bank"].values()) == 16384 and set(s["bank"]) == set(prior["bank"])
    assert all(s["masses"][t] == prior["masses"][t] for t in s["masses"]
               if t not in ("INFO_PAIR","PREDCODING","INTERACTION","SEQ_CERT"))
    result = dict(plan=sha(D/"WEIGHT_UPDATE_PLAN102.md"),source=sha(__file__),
        inputs={f:sha(D/f) for f in locks+["NN_ANALYSIS102.json","RAPFIAUDIT102.json","MULTIAUDIT102.json"]},
        prior_weights_sha256=before_sha,new_evidence=ids,
        operator_credits={**credits,"SEQ_CERT":rc},old_bank=prior["bank"],new_bank=s["bank"],
        old_masses=prior["masses"],new_masses=s["masses"],
        model_unchanged=sha(D/"PAIR_MODEL102.json"),
        scope="Fresh family evidence once; no price, neural weight, inference model or default policy refit.")
    tmp = wp.with_suffix(".json.tmp")
    write(tmp,s)
    tmp.replace(wp)
    write(D/"WEIGHT_UPDATE102.json",result)
    print("WEIGHT_UPDATE102",s["bank"],flush=True)

if __name__ == "__main__":
    main()
