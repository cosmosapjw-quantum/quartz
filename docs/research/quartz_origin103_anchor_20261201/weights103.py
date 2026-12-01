"""Evidence-tempered proposals. Each immutable arena lock credited exactly once."""
from paths103 import *
import math, copy, statistics as st
from weights100 import bank, proposal, step
def key(r):return json.dumps(r["family"],sort_keys=True,separators=(",",":"))
def paired(l,r,field,n):
    p={key(x):x for x in l};q={key(x):x for x in r}
    assert len(p)==n and set(p)==set(q)
    vals=[p[k][field]-q[k][field] for k in sorted(p)]
    return dict(mean=st.mean(vals),families=n,family_values=vals)
def main():
    s=read(D/"MATHHARNESS103.json")
    assert s["history"][-1]["stage"]=="103:C06"
    nn=read(D/"NN_ANALYSIS103.json");rp=read(D/"RAPFIAUDIT103.json");mu=read(D/"MULTIAUDIT103.json")
    assert nn["physical_totals"]["games"]==936 and rp["counts"]["games"]==144 and mu["total_games"]==504
    locknames=["NN_LOCK103.json","RAPFILOCK103.json","MULTILOCK103.json"]
    ids=["103:"+lane+":"+sha(D/name) for lane,name in zip(("fresh_nn","fresh_rapfi","fresh_multi"),locknames)]
    assert not any(i in [r["id"] for r in s["evidence"]] for i in ids)
    for name in locknames:
        for f in read(D/name)["files"]:
            assert sha(f["file"])==f["sha256"]
    prior=copy.deepcopy(s)
    arms=nn["primary"]["arms"]
    def ns(x,y):return dict(**paired(arms[x]["per_family"],arms[y]["per_family"],"net",20),contrast=[x,y])
    def rs(x,y):return dict(**paired(rp["arms"][x],rp["arms"][y],"utility",16),contrast=[x,y])
    credits={t:ns(x,y) for t,x,y in (("INFO_PAIR","FIXED_FULL","ANCH_PRIOR"),("PREDCODING","FIXED_DIFF","ANCH_PRIOR"),("INTERACTION","FIXED_FULL","FIXED_DIFF"),("HURDLE","KG_FULL","FIXED_FULL"))}
    for t,z in credits.items():s["masses"][t]*=math.exp(step(z["mean"],z["families"]))
    before=copy.deepcopy(prior["masses"])
    s["evidence"].append(dict(id=ids[0],credits=credits,before=before,after=copy.deepcopy(s["masses"]),scope="Four correlated projections of one fresh NN dataset, not independent likelihoods. Fixed vs prior isolates observations; KG vs fixed includes acquisition rule."))
    old=s["nn102_proposal"]["masses"];mapping={"PAID_PRIOR":"PAID_PRIOR","ANCH_PRIOR":"CAL_PRIOR","FIXED_DIFF":"FIXED_ADD","FIXED_FULL":"FIXED_FULL","KG_DIFF":"KG_ADD","KG_FULL":"KG_FULL"}
    s["nn103_proposal"]=proposal({a:old[b] for a,b in mapping.items()},{a:ns(a,"PAID_PRIOR") for a in mapping},ids[0])
    rc=rs("SEQ50","IFULL50");before=copy.deepcopy(s["masses"])
    s["masses"]["SEQ_CERT"]*=math.exp(step(rc["mean"],rc["families"]))
    s["evidence"].append(dict(id=ids[1],credits={"SEQ_CERT":rc},before=before,after=copy.deepcopy(s["masses"]),scope="Half-retained interleaved same-evaluator paired contrast."))
    ext={"D100":"D100","H50":"H50","IFULL50":"IFULL100","SEQ50":"SEQ100"}
    old=s["rapfi102_proposal"]["masses"]
    s["rapfi103_proposal"]=proposal({a:old[b] for a,b in ext.items()},{a:rs(a,"H50") for a in ext},ids[1])
    lanes={}
    for lane,z in mu["lanes"].items():
        old=s["multigame102_proposal"]["lanes"][lane]["masses"]
        def sig(a):
            if a=="H50":lo=hi=0.
            else:
                p={key(x):x for x in z["arms"][a]["families"]};q={key(x):x for x in z["arms"]["H50"]["families"]}
                assert len(p)==8 and set(p)==set(q)
                lo=st.mean(p[k]["utility_low"]-q[k]["utility_high"] for k in p);hi=st.mean(p[k]["utility_high"]-q[k]["utility_low"] for k in p)
            assert lo<=hi+1e-12
            return dict(mean=lo if lo>0 else hi if hi<0 else 0.,families=8,mean_interval=[lo,hi],contrast=[a,"H50"])
        lanes[lane]=proposal({a:old[b] for a,b in ext.items()},{a:sig(a) for a in ext},ids[2])
    s["multigame103_proposal"]=dict(lanes=lanes,evidence=ids[2],scope="Each game/size/evaluator separate; censor bound kept; no pooled Hex evidence.")
    s["evidence"].append(dict(id=ids[2],credits={},before=copy.deepcopy(s["masses"]),after=copy.deepcopy(s["masses"]),scope="Game-specific proposals only."))
    s["origin103_updates"]+=ids
    s["bank"]=bank(s["masses"]);assert sum(s["bank"].values())==16384 and set(s["bank"])==set(prior["bank"])
    s["calibration103_diagnostic"]=dict(source=sha(D/"FIT103.json"),oof=read(D/"FIT103.json")["oof"],independent_strength_observations=0)
    write(D/"MATHHARNESS103.json",s)
    write(D/"WEIGHT_UPDATE103.json",dict(ids=ids,credits={**credits,"SEQ_CERT":rc},old_masses=prior["masses"],new_masses=s["masses"],old_bank=prior["bank"],new_bank=s["bank"],source=sha(__file__),scope="One update per fresh lock, historical calibration diagnostic only."))
    print("WEIGHTS103",s["bank"],flush=True)
if __name__=="__main__":main()
