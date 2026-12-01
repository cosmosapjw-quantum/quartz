from paths106 import *
import math,statistics as st
from collections import defaultdict
from weights100 import bank,step,proposal

def main():
    w=read(D/"MATHHARNESS106.json")
    assert w["history"][-1]["stage"]=="106:C06" and not w["origin106_updates"]
    initial=w["masses"].copy();b0=w["bank"].copy()
    nn=read(D/"NN_AUDIT106.json");rap=read(D/"RAPFIAUDIT106.json");multi=read(D/"MULTIAUDIT106.json")
    assert not multi["errors"]
    ids={k:"106:fresh_"+k+":"+sha(D/f) for k,f in [("nn","NN_LOCK106.json"),("rapfi","RAPFILOCK106.json"),("multi","MULTILOCK106.json")]}
    assert not set(ids.values())&{x["id"] for x in w["evidence"]}
    def signal(v):
        return dict(mean=st.mean(v),families=len(v),family_values=v)
    ns={a:signal([r["net"]-p["net"] for r,p in zip(z,nn["families"]["PAID_PRIOR"])]) for a,z in nn["families"].items()}
    assert all(v["mean"]==0 for v in ns.values())
    # Both new arms are different hypotheses sharing the inherited anchor design mass.
    old=w["nn103_proposal"]["masses"]
    nprior={"PAID_PRIOR":old["PAID_PRIOR"],"HURDLE_R":old["ANCH_PRIOR"]/2,"HURDLE_T":old["ANCH_PRIOR"]/2}
    w["nn106_proposal"]=proposal(nprior,ns,ids["nn"])
    def event(k,credits,before,scope,**more):
        w["evidence"].append(dict(id=ids[k],credits=credits,before=before,after=w["masses"].copy(),scope=scope,**more))
    before=w["masses"].copy()
    w["masses"]["HURDLE"]*=math.exp(step(ns["HURDLE_R"]["mean"],ns["HURDLE_R"]["families"]))
    event("nn",{"HURDLE":ns["HURDLE_R"]},before,"Fresh family-clustered exploratory comparison. No switch; zero signal. Tactical candidate extension recorded as separate arm, not attributed to a different gene.",nn_signals=ns)
    def extprop(z,prior,delta,eid):
        groups=defaultdict(list)
        for p in z["pairs"]:
            assert p["equal"] and p["terminal"]
            lo,hi=p["utility_bounds"];assert lo==hi
            groups[p["family"]].append(lo)
        assert len(groups)==2 and all(len(x)==2 for x in groups.values())
        sig=signal([st.mean(groups[k]) for k in sorted(groups)])
        names=("IFULL100","SEQ100") if delta==1 else ("IFULL50","SEQ50")
        pr={k:prior["masses"][k] for k in names}
        out=proposal(pr,{names[0]:signal([0.,0.]),names[1]:sig},eid)
        out.update(retention=delta,reference="same selected retention FULL",prior_evidence=prior["evidence"])
        return out,sig
    before=w["masses"].copy()
    delta=read(D/"RAPFIPLAN106.json")["jobs"][0]["delta"]
    assert delta==1
    w["rapfi106_proposal"],rs=extprop(rap,w["rapfi102_proposal"],delta,ids["rapfi"])
    w["masses"]["SEQ_CERT"]*=math.exp(step(rs["mean"],rs["families"]))
    event("rapfi",{"SEQ_CERT":rs},before,"One fresh Rapfi paired economy contrast; matched histories. Credit is proposal weight, not playing-strength probability.")
    out={}
    for lane,z in multi["lanes"].items():
        delta=read(D/"MULTIPLAN106.json")["lanes"][lane]["jobs"][0]["delta"]
        prior=w["multigame102_proposal" if delta==1 else "multigame103_proposal"]["lanes"][lane]
        out[lane],_=extprop(z,prior,delta,ids["multi"])
    w["multigame106_proposal"]=dict(evidence=ids["multi"],lanes=out,scope="Separate evaluator/board-size signals; no pooled gene update; retention-specific prior authority.")
    event("multi",{},w["masses"].copy(),"Per-lane proposal only. Matched trajectories, no pooled evidence.",lanes={k:v["signals"] for k,v in out.items()})
    w["origin106_updates"]=list(ids.values())
    w["bank"]=bank(w["masses"]);assert sum(w["bank"].values())==16384 and set(w["bank"])==set(b0)
    write(D/"MATHHARNESS106.json",w)
    write(D/"WEIGHT_UPDATE106.json",dict(ids=ids,prior_mass=initial,new_mass=w["masses"],prior_bank=b0,new_bank=w["bank"],nn_signals=ns,rapfi_signal=rs,lane_signals={k:v["signals"] for k,v in out.items()},scope="Three fresh locks, once. No historical replay/development/timing credit."))
    counts=[nn["counts"],rap["counts"],*[x["counts"] for x in multi["lanes"].values()]]
    total={k:sum(c[k] for c in counts) for k in ("games","moves","calls")}
    assert total["games"]==248
    write(D/"C07_RESULTS106.json",dict(total=total,terminal=total["games"],external_pairs=rap["role_pairs"]+sum(x["role_pairs"] for x in multi["lanes"].values()),saved_calls=rap["saved_calls"]+sum(x["saved_calls"] for x in multi["lanes"].values()),nn_equal_paths=nn["contrasts"],development=read(D/"TACTICAL_AUDIT106.json")["counts"],scope="Fresh pilot, not P2; development separate."))
    print("C07",total,w["bank"],rs,flush=True)
if __name__=="__main__":main()
