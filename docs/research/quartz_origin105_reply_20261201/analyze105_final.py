"""Frozen cross-fit discriminator: same free action and shared fitted joint distribution."""
from paths105 import *
import numpy as np, math, gzip, collections, statistics, itertools
import anchor103 as prev
from probe105_repaired import audit, old_data
PRICE=.01
MODES={"O1":[0,1],"O2":[2,3],"JOINT":[0,1,2,3]}
ALPHAS=(.5,2.,8.)
def scale(X):
    m=X.mean(0);s=X.std(0);s[s<1e-12]=1.
    return m,s
def design(X,m,s):
    return np.column_stack([np.ones(len(X)),(X-m)/s])
def ridge(A,Y,alpha):
    pen=np.eye(A.shape[1])*alpha;pen[0,0]=0.
    return np.linalg.solve(A.T@A+pen,A.T@Y)
def inner_alpha(X,y):
    # Canonical-family order hash-fixed below; all rows distinct families.
    scores={}
    for a in ALPHAS:
        sq=[]
        for f in range(3):
            hold=np.arange(len(X))%3==f;m,s=scale(X[~hold])
            w=ridge(design(X[~hold],m,s),y[~hold],a)
            sq.extend((y[hold]-design(X[hold],m,s)@w)**2)
        scores[a]=float(np.mean(sq))
    return min(ALPHAS,key=lambda a:(scores[a],a)),scores
def fit(X,Y,O):
    alpha,inner=inner_alpha(X,Y);xm,xs=scale(X);om,os=scale(O)
    A=design(X,xm,xs);Z=np.column_stack([Y,(O-om)/os]);coef=ridge(A,Z,alpha)
    E=Z-A@coef
    # Fixed scale-respecting working covariance prior; not a true conditional certificate.
    S=(E.T@E+np.diag([1.,.01,.01,.01,.01]))/(len(X)+2)
    assert np.linalg.eigvalsh(S).min()>0
    return (xm,xs,om,os,coef,S,alpha,inner)
def evsi(m,v):
    s=math.sqrt(max(v,0.));d=abs(m)
    if s==0:return 0.
    z=d/s
    return max(0.,s*math.exp(-.5*z*z)/math.sqrt(2*math.pi)-.5*d*math.erfc(z/math.sqrt(2)))
def modes(v):
    return [(v[0]+v[1])/math.sqrt(2),(v[1]-v[0])/math.sqrt(2)]
def summarize(rows):
    out={}
    for mode in MODES:
        rr=[r for r in rows if r["mode"]==mode]
        v={k:float(np.mean([r[k] for r in rr])) for k in ("mse_free","mse_post","free_utility_vs_b","fixed_delta","gated_delta","fixed_regret","free_regret","gain","actual_charge","resolved_fraction","buy","changed","payoff_delta","gated_payoff_delta")}
        x=np.array([r["fixed_delta"] for r in rr]);g=np.array([r["gated_delta"] for r in rr])
        v.update(n=len(rr),fixed_positive=int((x>1e-12).sum()),fixed_negative=int((x< -1e-12).sum()),
                 gated_positive=int((g>1e-12).sum()),gated_negative=int((g< -1e-12).sum()),
                 loo_fixed=[float((x.sum()-x.max())/(len(x)-1)),float((x.sum()-x.min())/(len(x)-1))],
                 loo_gated=[float((g.sum()-g.max())/(len(g)-1)),float((g.sum()-g.min())/(len(g)-1))])
        # Empirical-support bootstrap only, no generalization claim.
        rng=np.random.default_rng(10501);ii=rng.integers(0,len(rr),size=(8192,len(rr)))
        v["ordinary_bootstrap_fixed95"]=np.quantile(x[ii].mean(1),[.025,.975]).tolist()
        v["ordinary_bootstrap_gated95"]=np.quantile(g[ii].mean(1),[.025,.975]).tolist()
        out[mode]=v
    return out
def main():
    lock=read(D/"LOCK105.json");assert lock["freeze"]==sha(D/"FREEZE105_REPAIR.json")
    for f,h in read(D/"FREEZE105_REPAIR.json")["files"].items():assert sha(f)==h,f
    data=old_data();obs=[];ct=collections.Counter();families=set()
    planned={(j["seed"],tuple(j["history"])):j for j in read(D/"AMEND105.json")["roots"]}
    for f in lock["files"]:
        assert sha(f["file"])==f["sha256"];c=collections.Counter()
        for line in gzip.open(f["file"],"rt"):
            q=json.loads(line);j=q["job"];r=q["receipt"];k=j["seed"],tuple(j["history"])
            assert planned.pop(k)==j and j["family"] not in families
            families.add(j["family"]);audit(r,j,data[k])
            y=q["target"];old=data[k]["continuations"];ys=[g["actor"]*g["winner"] for g in old];cs=[g["own_calls"] for g in old]
            assert y==dict(Y=ys,C=cs,D=ys[1]-ys[0]-PRICE*(cs[1]-cs[0]))
            z=r["anchor103"];c.update(roots=1,calls=r["actual_nn"],additional=r["actual_nn"]-1,visits=r["visits"])
            for v in z["replies105"]:c[v["status"]]+=1
            if not all(v["status"]=="observed" for v in z["replies105"]):continue
            O=np.r_[modes([v["root_return"] for v in z["visits"]]),modes([v["root_return"] for v in z["replies105"]])]
            c1=sum(v["physical"] for v in z["visits"]);c2=sum(v["physical"] for v in z["replies105"])
            obs.append(dict(family=j["family"],seed=j["seed"],history=j["history"],X=prev.feature(r["initial103"],j["seed"]).tolist(),D=y["D"],Ygap=ys[1]-ys[0],O=O.tolist(),c1=c1,c2=c2,cpu_ns=r["cpu_ns"],proof_ns=sum(v.get("proof_ns",0) for v in z["replies105"])))
        assert dict(c)==f["counts"];ct.update(c)
    assert not planned and dict(ct)==lock["counts"]
    # Compare all channels on identical complete-case support. Report exclusions.
    obs.sort(key=lambda r:hashlib.sha256(str(r["family"]).encode()).hexdigest())
    assert len(obs)>=24
    X=np.asarray([r["X"][1:] for r in obs]);Y=np.asarray([r["D"] for r in obs]);O=np.asarray([r["O"] for r in obs])
    rows=[];folds=[]
    for f in range(3):
        test=np.arange(len(obs))%3==f
        xm,xs,om,os,coef,S,alpha,inner=fit(X[~test],Y[~test],O[~test])
        mu=design(X[test],xm,xs)@coef;Oz=(O[test]-om)/os
        folds.append(dict(fold=f,train=int((~test).sum()),test=int(test.sum()),alpha=alpha,inner_mse=inner,obs_train_scale=os.tolist(),cov=S.tolist()))
        for rowidx,j in enumerate(np.flatnonzero(test)):
            r=obs[j];m=float(mu[rowidx,0]);dval=r["D"];free=int(m>0)
            for name,idx in MODES.items():
                ii=np.array(idx)+1;V=S[np.ix_(ii,ii)];c=S[ii,0];w=np.linalg.solve(V,c);v=float(c@w)
                post=float(m+w@(Oz[rowidx,idx]-mu[rowidx,ii]));action=int(post>0)
                g=evsi(m,v);actual=PRICE*(r["c1"] if name=="O1" else r["c1"]+r["c2"])
                # Conservative fixed charges are pre-decision; actual calls are post-decision cost.
                charge=PRICE*(2 if name=="O1" else 4);buy=int(g>charge);delta=dval*(action-free)-actual
                rows.append(dict(family=r["family"],seed=r["seed"],fold=f,mode=name,D=dval,free=free,action=action,mean=m,post=post,
                    mse_free=(dval-m)**2,mse_post=(dval-post)**2,free_utility_vs_b=dval*free,
                    fixed_delta=delta,gated_delta=delta*buy,free_regret=max(dval,0)-dval*free,
                    fixed_regret=max(dval,0)-dval*action+actual,gain=g,actual_charge=actual,
                    resolved_fraction=v/S[0,0],buy=buy,changed=int(action!=free),
                    payoff_delta=r["Ygap"]*(action-free),gated_payoff_delta=r["Ygap"]*(action-free)*buy))
    by={(r["family"],r["mode"]):r for r in rows};assert len(by)==3*len(obs)
    comparison={}
    for name in ("O2","JOINT"):
        x=np.array([by[r["family"],name]["fixed_delta"]-by[r["family"],"O1"]["fixed_delta"] for r in obs])
        y=np.array([by[r["family"],name]["mse_post"]-by[r["family"],"O1"]["mse_post"] for r in obs])
        comparison[name+"_minus_O1"]=dict(mean_fixed_delta=float(x.mean()),mean_mse_delta=float(y.mean()),positive_families=int((x>1e-12).sum()),negative_families=int((x< -1e-12).sum()))
    report=dict(counts=dict(ct),complete_families=len(obs),excluded_families=len(families)-len(obs),folds=folds,
        target_stats=dict(mean=float(Y.mean()),positive=int((Y>0).sum()),negative=int((Y<0).sum()),zero=int((Y==0).sum()),oracle_gain_from_b=float(np.maximum(Y,0).mean()),
        raw_observation_sd=O.std(0).tolist(),correlation_with_D=np.corrcoef(np.column_stack([Y,O]),rowvar=False)[0,1:].tolist()),
        channels=summarize(rows),comparisons=comparison,lock=sha(D/"LOCK105.json"),scope="Post-audit historical development, unique family, nested alpha selection on training D MSE; shared free and joint covariance for all modes; fixed/gated offline decisions, not deployed or new strength.")
    write(RUN/"OOF105.json",rows);write(D/"ANALYSIS105.json",report)
    print("ANALYSIS105",json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()
