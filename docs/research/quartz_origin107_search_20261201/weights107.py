from paths107 import *
from weights100 import proposal
from collections import defaultdict
import statistics as st
def signal(bounds):
    lo=st.mean(x[0] for x in bounds);hi=st.mean(x[1] for x in bounds);assert lo<=hi+1e-12
    return dict(mean=lo if lo>0 else hi if hi<0 else 0.,families=len(bounds),family_bounds=bounds,mean_bounds=[lo,hi],scope="Conservative interval signal; no censor imputation")
def main():
    w=read(D/"MATHHARNESS107.json");assert w["history"][-1]["stage"]=="107:C06"
    initial=w["masses"].copy();bank=w["bank"].copy()
    audits={"rapfi":read(D/"RAPFIAUDIT107.json"),"multi":read(D/"MULTIAUDIT107.json")}
    ids={k:"107:fresh_"+k+":"+sha(D/f) for k,f in (("rapfi","RAPFILOCK107.json"),("multi","MULTILOCK107.json"))}
    assert not set(ids.values())&{r["id"] for r in w["evidence"]}
    out={}
    for kind,a in audits.items():
        lanes={}
        for lane,z in a["lanes"].items():
            if lane=="rapfi":
                prior0=w["rapfi106_proposal"]["masses"];pr={"B128":1.,"SEQ64":prior0["SEQ100"],"SKIP64":prior0["IFULL100"]}
                names={"SEQ64":"SEQ64","SKIP64":"SKIP64"};base="B128"
            else:
                prior0=w["multigame106_proposal"]["lanes"][lane]["masses"]
                pr={"B32":1.,"ADAPT_FULL":next(v for k,v in prior0.items() if k.startswith("IFULL")),"ADAPT_SEQ":next(v for k,v in prior0.items() if k.startswith("SEQ"))}
                names={"IFULL50":"ADAPT_FULL","SEQ50":"ADAPT_SEQ"};base="B32"
            sig={base:signal([[0.,0.],[0.,0.]])}
            for arm,name in names.items():
                sig[name]=signal([p["net_bounds"] for p in z["vs_mirror"][arm]])
            x=proposal(pr,sig,ids[kind]);x.update(reference=base,scope="Fresh two-family per-lane proposal. Actual payoff+call utility against mirror, not independent posterior. Map old retention-specific masses to new cap policy; all histories preserved.")
            pgroup=defaultdict(list)
            for p in z["pairs"]:pgroup[p["family"]].append(p["utility_bounds"])
            assert len(pgroup)==2 and all(len(v)==2 for v in pgroup.values())
            x["paired_policy_contrast"]=signal([[st.mean(b[i] for b in pgroup[f]) for i in range(2)] for f in sorted(pgroup)])
            x["cost_only_observed"]=dict(saved_calls=z["saved_calls"],same_histories=z["equal_history"],pairs=z["role_pairs"])
            lanes[lane]=x
        w[("rapfi107_proposal" if kind=="rapfi" else "multigame107_proposal")]=dict(lanes=lanes,evidence=ids[kind],scope="Separate lane proposals; no pooled cross-game raw gene signal")
        w["evidence"].append(dict(id=ids[kind],credits={},before=w["masses"].copy(),after=w["masses"].copy(),scope="Fresh lane-specific proposal update only. New cap or mask phenotype, no unjustified global gene attribution."))
        w["origin107_updates"].append(ids[kind]);out.update(lanes)
    assert w["masses"]==initial and w["bank"]==bank and sum(bank.values())==16384
    write(D/"MATHHARNESS107.json",w)
    write(D/"WEIGHT_UPDATE107.json",dict(ids=ids,global_bank=bank,lanes=out,scope="Fresh evidence exactly once; development proposal separate; all 15 global gene masses preserved, lane masses updated."))
    counts=[z["counts"] for a in audits.values() for z in a["lanes"].values()]
    total={k:sum(x[k] for x in counts) for k in ("games","moves","calls","terminal","censored")}
    assert total==dict(games=80,moves=1217,calls=39818,terminal=78,censored=2),total
    multi=audits["multi"]["lanes"];rap=audits["rapfi"]["lanes"]["rapfi"]
    write(D/"C07_RESULTS107.json",dict(total=total,dev=read(D/"DISCOVERY_AUDIT107.json")["counts"],generic_pairs=sum(z["role_pairs"] for z in multi.values()),generic_same_history=sum(z["equal_history"] for z in multi.values()),generic_calls_saved=sum(z["saved_calls"] for z in multi.values()),rapfi=rap,scope="Fresh external only; NN source failed diagnostic, no new fresh NN games."))
    print("C07",total,"generic savings",sum(z["saved_calls"] for z in multi.values()),"Rapfi skip minus seq",rap["mean_utility_bounds"],flush=True)
    for lane,x in out.items():print(lane,x["probabilities"],flush=True)
if __name__=="__main__":main()
