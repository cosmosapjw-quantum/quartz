"""Nested family-disjoint estimation and fixed/shared free/paid comparisons."""
from paths106 import *
import numpy as np,collections,math,statistics as st
from data106 import load
from hurdle106 import Hurdle,Ridge,score,PRICE,CLASSES
def folds(rows,n=3,salt="outer"):
    fs=sorted({r["family"] for r in rows},key=lambda f:hashlib.sha256((salt+str(f)).encode()).hexdigest())
    out={f:i%n for i,f in enumerate(fs)}
    return [[r for r in rows if out[r["family"]]==i] for i in range(n)]
def without(rows,test):
    fs={r["family"] for r in test};return [r for r in rows if r["family"] not in fs]
def meanfam(rr,k):
    d=collections.defaultdict(list)
    for r in rr:d[r["family"]].append(r[k])
    return float(st.mean(st.mean(v) for v in d.values()))
def delta(r):return r["W"]-PRICE*r["K"]
def evaluate(model,rows,name):
    res=[]
    for r in rows:
        p=model.predict(r["X"]) if model else dict(mean=0.,risk_score=0.)
        a=score(p);d=delta(r);z=dict(family=r["family"],seed=r["seed"],h=r["h"],arm=name,action=a,D=d,payoff=r["W"]*a,net=d*a,regret=max(0.,d)-d*a,mse=(p["mean"]-d)**2,mean=p["mean"],risk=p["risk_score"])
        if "p" in p:
            pp=np.asarray(p["p"]);one=np.eye(5)[r["W"]+2]
            z.update(brier=float(np.sum((pp-one)**2)),logloss=-math.log(pp[r["W"]+2]),p=p["p"])
        res.append(z)
    return res
def make(name,rows,cfgs):
    if name=="PARENT":return None
    if name=="RIDGE":return Ridge(rows)
    return Hurdle(rows,cfgs[name])
def nested_choice(rows,cfgs,allow_parent=True):
    names=(["PARENT","RIDGE"] if allow_parent else [])+list(cfgs);res={n:[] for n in names}
    for test in folds(rows,salt="inner"):
        train=without(rows,test)
        for n in names:res[n]+=evaluate(make(n,train,cfgs),test,n)
    v={n:meanfam(rr,"net") for n,rr in res.items()}
    best=max(names,key=lambda n:(v[n],n=="PARENT",n=="RIDGE",n))
    return best,v
def summary(rows):
    v={k:meanfam(rows,k) for k in ("net","payoff","regret","mse")}
    v["switches"]=sum(r["action"] for r in rows);v["records"]=len(rows)
    calibrated=[r for r in rows if "brier" in r]
    v["probability_records"]=len(calibrated)
    if calibrated:v.update(brier=meanfam(calibrated,"brier"),logloss=meanfam(calibrated,"logloss"))
    return v
def info_summary(rows):
    return {k:meanfam(rows,k) for k in ("fixed_delta","gated_delta","fixed_vs_b","gated_vs_b","mse_post","modeled_evsi","tower_gap","buy","switch","payoff_delta","post_logloss","post_brier")}
def cv(rows,cfgs,channels=False,aug=None):
    allrows=collections.defaultdict(list);info=collections.defaultdict(list);selections=[]
    for fold,test in enumerate(folds(rows)):
        train=without(rows,test)
        if aug is not None:train=without(aug,test)
        # Same outer split, inner choice only on training families.
        best,signals=nested_choice(train,cfgs,True);besth=max(cfgs,key=lambda n:(signals[n],n))
        selections.append(dict(fold=fold,train=len(train),test=len(test),choice=best,best_hurdle=besth,inner=signals))
        for name in ["PARENT","RIDGE",*cfgs]:
            rr=evaluate(make(name,train,cfgs),test,name);allrows[name]+=rr
            if name==best:allrows["NESTED"] += [dict(r,arm="NESTED") for r in rr]
            if name==besth:allrows["NESTED_HURDLE"] += [dict(r,arm="NESTED_HURDLE") for r in rr]
        if channels:
            # Fit all channels on exactly the same matched training support, freeze shared free.
            base=Hurdle(train,cfgs[besth]);free=make(best,train,cfgs)
            for name,inds in [("O1",[0,1]),("O2",[2,3]),("JOINT",[0,1,2,3])]:
                mod=Hurdle(train,cfgs[besth],inds);charge=.02 if name=="O1" else .04
                for r in test:
                    m=base.predict(r["X"])["mean"];p=free.predict(r["X"]) if free else dict(mean=0.,risk_score=0.);a0=score(p)
                    q=mod.predict(r["X"],r["O"]);a1=score(q);d=delta(r)
                    w=base.weights(r["X"]);w=w/w.sum()
                    # Same conditional x empirical distribution, use all training observation samples.
                    post=np.asarray([mod.predict(r["X"],u["O"])["mean"] for u in train])
                    G=float(w@np.maximum(post,0))-max(m,0.)
                    buy=int(G>charge);gain=d*(a1-a0)-charge
                    info[name].append(dict(family=r["family"],seed=r["seed"],h=r["h"],fold=fold,D=d,free=a0,action=a1,
                        fixed_delta=gain,gated_delta=gain*buy,fixed_vs_b=d*a1-charge,gated_vs_b=d*a0+gain*buy,
                        mse_post=(d-q["mean"])**2,modeled_evsi=G,tower_gap=float(w@post)-m,buy=buy,switch=int(a0!=a1),
                        payoff_delta=r["W"]*(a1-a0),post_logloss=-math.log(q["p"][r["W"]+2]),post_brier=float(np.sum((np.asarray(q["p"])-np.eye(5)[r["W"]+2])**2))))
    return dict(arms={a:summary(r) for a,r in allrows.items()},selection=selections,info={a:info_summary(r) for a,r in info.items()}),dict(arms=allrows,info=info)
def main():
    old,matched=load();cfgs=read(D/"MUTATIONS106.json")["configs"]
    a,ar=cv(old,cfgs);b,br=cv(matched,cfgs,True);c,cr=cv(matched,cfgs,False,aug=old)
    best,signals=nested_choice(old,cfgs,True);bh=max(cfgs,key=lambda n:(signals[n],n))
    # Actual retained model is a named exploratory hurdle even if nested chooses parent.
    write(D/"FIT106.json",dict(old=a,matched=b,augmented_matched=c,full_selection=best,full_hurdle=bh,full_inner=signals,
        old_count=len(old),matched_count=len(matched),scope="Development-only nested cross-validation; same family exclusions; no new strength credit. Empirical acquisition heuristic may violate tower consistency."))
    write(RUN/"OOF106.json",dict(old=ar,matched=br,augmented=cr))
    write(D/"FREE_MODEL106.json",dict(rows=old,config=cfgs[bh],id=bh,selector_inner=best,scope="Frozen old-only exploratory hurdle; no fresh results"))
    for k,v in [("old",a),("matched",b),("augmented",c)]:
        print(k,[(i,v["arms"][i]) for i in ("PARENT","RIDGE","NESTED","NESTED_HURDLE")],flush=True)
        if v["info"]:print("INFO",v["info"],flush=True)
    print("SELECTED106",best,bh,cfgs[bh],flush=True)
if __name__=="__main__":main()
