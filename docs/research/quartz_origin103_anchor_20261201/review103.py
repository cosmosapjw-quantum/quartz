"""Separate raw-evidence aggregate and counterfactual attribution; no imports of original analysis."""
from paths103 import *
from collections import Counter,defaultdict
import gzip,math,statistics as st
def records(lock):
    for z in read(D/lock)["files"]:
        f=Path(z["file"]);assert sha(f)==z["sha256"],f
        with gzip.open(f,"rt") as g:
            for l in g:yield z,json.loads(l)
def same(x,y):
    return x["history"]==y["history"] and x.get("winner",x.get("returns"))==y.get("winner",y.get("returns"))
def nn():
    a=read(D/"NN_ANALYSIS103.json");p=read(D/"NN_PLAN103.json")
    data={};ct=Counter()
    for z,g in records("NN_LOCK103.json"):
        f=g["job"]["family"];c=g["color"];r=g["arm"];k=(f,g["seed"],r,c)
        assert k not in data
        own=sum(x["calls"] for x in g["rows"] if x["side"]==c)
        data[k]=dict(game=g,own=own,Y=c*g["winner"])
        ct.update(games=1,calls=sum(x["calls"] for x in g["rows"]),moves=len(g["rows"]))
    assert dict(ct)==a["physical_totals"]
    traj={}
    for r in p["nn_arms"]:
        if r=="PAID_PRIOR":continue
        cs=Counter();events=[]
        for (f,seed,arm,c),x in data.items():
            if arm!=r:continue
            b=data[f,seed,"PAID_PRIOR",c]
            g=x["game"];h=b["game"]
            cs["pairs"]+=1;cs["equal_history"]+=int(g["history"]==h["history"]);cs["equal_payoff"]+=int(x["Y"]==b["Y"])
            if not same(g,h):
                common=0
                for u,v in zip(g["rows"],h["rows"]):
                    if u["move"]!=v["move"]:
                        assert u["history"]==v["history"]
                        diff=dict(ply=len(u["history"]),state=u["history"],move=u["move"],parent_move=v["move"],arm=u["arm"],
                                  anchor=u["receipt"].get("anchor103"),model=u["receipt"].get("model103"))
                        break
                    common+=1
                else:raise AssertionError("history differs without first divergent move")
                events.append(dict(family=f,seed=seed,color=c,primary=g["job"]["primary"],Y=x["Y"],parent_Y=b["Y"],calls=x["own"],parent_calls=b["own"],first=diff))
        traj[r]=dict(counts=dict(cs),divergences=events)
    for r in p["nn_arms"]:
        for split,primary in (("primary",True),("proof",False)):
            q=[x for (f,sd,arm,c),x in data.items() if arm==r and x["game"]["job"]["primary"]==primary]
            v=a[split]["arms"][r]["summary"]
            assert len(q)==v["physical_games"]
            assert sum(x["Y"]==1 for x in q)==v["W"] and sum(x["Y"]==-1 for x in q)==v["L"]
            assert sum(x["own"] for x in q)==v["own_calls_total"]
            assert math.isclose(st.mean(x["Y"]-.01*x["own"] for x in q),v["net"],abs_tol=1e-12)
    # Compare the paid choices to the independently computed free prior at their actual roots.
    buy=[]
    for x in data.values():
        g=x["game"]
        if g["arm"] not in ("KG_DIFF","KG_FULL"):continue
        for row in g["rows"]:
            z=row["receipt"].get("anchor103")
            if z and z["bought"]:
                t=row["receipt"]["model103"][0];post=row["receipt"]["model103"][-1]
                buy.append(dict(arm=g["arm"],family=g["job"]["family"],seed=g["seed"],color=g["color"],history=row["history"],Y=x["Y"],prior_mean=t["m"],anchored_gain=t["gain"],pure_evsi=t["evsi"],chosen=z["chosen"],free_choice=z["pair"][int(t["m"]>0)],posterior=post["posterior"],extra_calls=z["physical_after"]-z["physical_before"]))
    return dict(totals=dict(ct),parent_trajectory_pairs=traj,kg_buys=buy)
def rapfi():
    a=read(D/"RAPFIAUDIT103.json");data={};ct=Counter()
    for z,g in records("RAPFILOCK103.json"):
        k=(g["job"]["family"],g["arm"],g["color"]);assert k not in data
        c=g["color"];data[k]=g
        ct.update(games=1,moves=len(g["rows"]),calls=sum(r["calls"] for r in g["rows"]))
    assert dict(ct)==a["counts"]
    for r in a["arms"]:
        if r=="B128":continue
        q=[g for (f,arm,c),g in data.items() if arm==r]
        Y=[g["color"]*g["winner"] for g in q];C=[sum(x["calls"] for x in g["rows"] if x["side"]==g["color"]) for g in q]
        assert math.isclose(st.mean(C),st.mean(x["own_calls"] for x in a["arms"][r]),abs_tol=1e-12)
        assert math.isclose(st.mean(Y),st.mean(x["payoff"] for x in a["arms"][r]),abs_tol=1e-12)
    cs=Counter()
    for (f,r,c),g in data.items():
        if r!="IFULL50":continue
        e=data[f,"SEQ50",c];cs["pairs"]+=1;cs["equal_history"]+=same(g,e)
        assert same(g,e)
        assert len(g["rows"])==len(e["rows"])
        for x,y in zip(g["rows"],e["rows"]):
            assert x["history"]==y["history"] and x["move"]==y["move"] and x["arm"]==y["arm"] if x["arm"]=="B128" else x["history"]==y["history"] and x["move"]==y["move"]
            d=x["calls"]-y["calls"]
            assert d>=0 and d<=2 and (x["side"]==c or d==0)
            cs["calls_saved"]+=d
            if x["side"]==c:cs["own_calls_saved"]+=d
    assert cs["pairs"]==a["trajectories"]["role_pairs"] and cs["equal_history"]==a["trajectories"]["equal_history"]
    return dict(totals=dict(ct),paired=dict(cs))
def multi():
    a=read(D/"MULTIAUDIT103.json");p=read(D/"MULTIPLAN103.json")
    data=defaultdict(dict);cs=defaultdict(Counter)
    for z,g in records("MULTILOCK103.json"):
        l=z["lane"]
        if g["kind"]!="game":continue
        k=(g["job"]["family"],g["arm"],g["color"]);assert k not in data[l]
        data[l][k]=g;cs[l].update(games=1,moves=len(g["rows"]),calls=sum(x["receipt"]["calls"] for x in g["rows"]),terminal=int(g["terminal"]),censored=int(not g["terminal"]))
    results={}
    for l,ds in data.items():
        q=a["lanes"][l]
        assert all(cs[l][k]==q["counts"].get(v,0) for k,v in (("games","games"),("moves","moves"),("calls","game_calls"),("terminal","terminal"),("censored","censored")))
        r=Counter()
        for (f,arm,c),g in ds.items():
            if arm!="IFULL50":continue
            e=ds[f,"SEQ50",c];r["pairs"]+=1;r["equal_history"]+=int(g["history"]==e["history"]);r["equal_status"]+=int((g["terminal"],g["returns"],g["censor"])==(e["terminal"],e["returns"],e["censor"]))
            if g["history"]!=e["history"]:continue
            assert len(g["rows"])==len(e["rows"])
            for x,y in zip(g["rows"],e["rows"]):
                assert x["h"]==y["h"] and x["receipt"]["move"]==y["receipt"]["move"]
                d=x["receipt"]["calls"]-y["receipt"]["calls"];r["calls_saved_matched_histories"]+=d
                if x["player"]==c:r["own_calls_saved_matched_histories"]+=d
        assert r["pairs"]==q["trajectory_checks"]["role_pairs"] and r["equal_history"]==q["trajectory_checks"]["equal_histories"]
        results[l]=dict(totals=dict(cs[l]),paired=dict(r))
    assert sum(x["totals"]["games"] for x in results.values())==504
    return results
def weights():
    x=read(D/"WEIGHT_UPDATE103.json");s=read(D/"MATHHARNESS103.json")
    assert len(s["bank"])==15 and sum(s["bank"].values())==16384
    assert len(set(x["ids"]))==3 and all(sum(e["id"]==i for e in s["evidence"])==1 for i in x["ids"])
    for k,v in x["old_masses"].items():
        y=x["credits"].get(k);factor=1.
        if y:
            factor=math.exp(max(-1,min(1,y["families"]/(y["families"]+8)*y["mean"]/.10)))
        assert math.isclose(x["new_masses"][k],v*factor,rel_tol=1e-12,abs_tol=1e-12)
    assert x["new_bank"]==s["bank"] and x["new_masses"]==s["masses"]
    return dict(ids=x["ids"],bank_sum=sum(s["bank"].values()),masses=len(s["masses"]),unique_evidence=True)
if __name__=="__main__":
    mode=sys.argv[1] if len(sys.argv)>1 else "full"
    out=dict(scope="Separate raw aggregate and matched trajectory audit, same-context. No native reviewer.",nn=nn(),rapfi=rapfi())
    if mode=="full":out.update(multi=multi(),weights=weights())
    f=D/("REVIEW_RAW103.json" if mode=="full" else "NN_RAPFI_REVIEW103.json")
    write(f,out)
    print("REVIEW103",out["nn"]["totals"],out["rapfi"]["paired"],out.get("weights"),flush=True)
