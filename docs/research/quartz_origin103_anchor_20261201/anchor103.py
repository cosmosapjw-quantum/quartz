"""Parent-aligned label collection and anchored information acquisition."""
from paths103 import *
import math, collections as C, numpy as np, gzip, random, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import native103 as native, native101, live95 as old, neural100
PRICE=.01
ARMS=("PAID_PRIOR","ANCH_PRIOR","FIXED_DIFF","FIXED_FULL","KG_DIFF","KG_FULL")
OLD=ROOT.parent/"quartz_origin102_information_run_20261201/mcts_native102"
def feature(s,seed):
    b,r=s["pair"]
    p={e[0]:e[3] for e in s["edges"]}
    g={a:np.asarray(v[:6],float) for a,v in s["geometry"]}
    h=s["history"]
    return np.array([1.,len(h)/49.,float(len(h)%2),float(seed==41),float(seed==211),
                     math.log(max(p[r],1e-12)/max(p[b],1e-12)), *((g[r]-g[b])/4.)],float)
def obs(receipt):
    b,r=[v["root_return"] for v in receipt["visits"]]
    return np.array([(b+r)/math.sqrt(2),(r-b)/math.sqrt(2)],float)
def gain(m,s):
    if s==0:return max(m,0.)
    z=m/s
    return max(0.,s*math.exp(-z*z/2)/math.sqrt(2*math.pi)+.5*m*math.erfc(-z/math.sqrt(2)))
class Fit:
    def __init__(self,a):
        self.M,self.P,self.S=[np.asarray(a[k],float) for k in ("M","P","S")]
        assert np.linalg.eigvalsh(self.S).min()>0
        self.kernels={}
        for mode,ids in (("DIFF",[2]),("FULL",[1,2])):
            V=self.S[np.ix_(ids,ids)];c=self.S[ids,0];w=np.linalg.solve(V,c)
            self.kernels[mode]=(ids,w,float(c@w))
    def pred(self,x,mode,o=None):
        mu=x@self.M;t=float(1+x@self.P@x)
        ids,w,v=self.kernels[mode];s2=t*v
        m=float(mu[0]);g=gain(m,math.sqrt(s2));post=m
        if o is not None:post=float(m+w@(o[np.array(ids)-1]-mu[ids]))
        return dict(m=m,s2=s2,v=float(t*self.S[0,0]),gain=g,evsi=g-max(m,0.),mu_o=mu[1:].tolist(),posterior=post)
class Policy:
    def __init__(self,arm,seed,model=None):
        self.arm,self.seed,self.model=arm,seed,model;self.trace=[]
    def initial(self,s):
        self.pair=s["pair"];b,r=self.pair
        if self.arm in ("STOP","COLLECT"):
            self.trace.append(dict(pair=self.pair,buy=self.arm=="COLLECT"))
            return dict(buy=True) if self.arm=="COLLECT" else dict(buy=False,move=b)
        self.x=feature(s,self.seed);self.mode="DIFF" if self.arm.endswith("DIFF") else "FULL"
        p=self.model.pred(self.x,self.mode)
        buy=self.arm.startswith("FIXED") or (self.arm.startswith("KG") and p["gain"]>2*PRICE)
        self.trace.append(dict(pair=self.pair,buy=buy,**p))
        if buy:return dict(buy=True)
        return dict(buy=False,move=r if self.arm=="ANCH_PRIOR" and p["m"]>0 else b)
    def observe(self,s):
        if self.arm=="COLLECT":return self.pair[0]
        p=self.model.pred(self.x,self.mode,obs(s));move=self.pair[int(p["posterior"]>0.)]
        self.trace.append(dict(observation=obs(s).tolist(),move=move,**p));return move
def move(s,h,a,seed,ctx,m,model=None):
    if a=="B32":
        return old.nn_move(s,h,a,seed,ctx,m)
    if a=="PAID_PRIOR":
        r=s.paid(h,seed,a,ctx,audit=True)
    else:
        r=s.anchored(h,seed,ctx,Policy(a,seed,model))
    return dict(move=int(r["move"]),calls=r["actual_nn"],visits=r.get("visits",0),cap=r["cap"],route=r["kind"],arm=a,history=h.copy(),cpu_ns=r["cpu_ns"],wall_ns=r["wall_ns"],receipt=r,request=r["request101"],trace=r.get("readout101",{}).get("trace",[]))
def continuation(s,h,seed,ctx,m,b):
    actor=1-2*(len(h)%2);h=h+[b];rows=[];start=s.ev.rows
    while old.outcome(h) is None:
        side=1-2*(len(h)%2);r=move(s,h,"PAID_PRIOR" if side==actor else "B32",seed,ctx,m)
        r["side"]=side;rows.append(r);h=h+[r["move"]]
    assert s.ev.rows-start==sum(r["calls"] for r in rows)
    return dict(history=h,winner=old.outcome(h),rows=rows,actor=actor,own_calls=sum(r["calls"] for r in rows if r["side"]==actor))
def collect(seed):
    jobs=[j for j in read(D/"CAL_PLAN103.json")["jobs"] if j["seed"]==seed]
    _,m,_=old.load();ctx=old.nn_setup();path=RUN/f"CAL103_{seed}.jsonl.gz"
    assert not path.exists()
    ct=C.Counter()
    with native.Native103(old.load_eval(seed)) as s,gzip.open(str(path)+".partial","wt",compresslevel=3) as out:
        for j in jobs:
            h=j["history"]
            if old.outcome(h) is not None:
                ct["terminal"]+=1;continue
            r=s.anchored(h,seed,ctx,Policy("COLLECT",seed))
            z=r.get("anchor103")
            item=dict(job=j,receipt=r)
            ct["roots"]+=1;ct["root_calls"]+=r["actual_nn"]
            if z:
                b,c=z["pair"]
                if "b" in j:assert [b,c]==[j["b"],j["r"]],(j,z)
                assert z["bought"] and z["chosen"]==b and len(z["visits"])==2
                gs=[continuation(s,h,seed,ctx,m,a) for a in (b,c)]
                item["continuations"]=gs
                ct["pairs"]+=1;ct["games"]+=2;ct["calls"]+=sum(v["calls"] for g in gs for v in g["rows"])
            out.write(json.dumps(item,separators=(",",":"),allow_nan=False)+"\n");out.flush()
        assert s.ev.rows==s.checked==ct["root_calls"]+ct["calls"]
    Path(str(path)+".partial").rename(path)
    return dict(seed=seed,file=str(path),sha256=sha(path),counts=dict(ct))
def fit_arrays(X,Z,w):
    A=2*np.eye(X.shape[1])+X.T@(w[:,None]*X)
    P=np.linalg.solve(A,np.eye(len(A)));M=np.linalg.solve(A,X.T@(w[:,None]*Z))
    E=Z-X@M
    S=(np.diag([1.,.01,.01])+E.T@(w[:,None]*E)+2*M.T@M)/(2+w.sum())
    S=(S+S.T)/2
    return dict(M=M.tolist(),P=P.tolist(),S=S.tolist())
def fit():
    lock=read(D/"CAL_LOCK103.json");records=[]
    import audit_main100 as oracle
    for z in lock["files"]:
        assert sha(z["file"])==z["sha256"]
        with gzip.open(z["file"],"rt") as src:
            for l in src:
                q=json.loads(l)
                if "continuations" not in q:continue
                j,r=q["job"],q["receipt"];pair=r["anchor103"]["pair"];gs=q["continuations"]
                for a,g in zip(pair,gs):
                    assert g["history"][:len(j["history"])+1]==j["history"]+[a]
                    h=j["history"]+[a]
                    for row in g["rows"]:
                        assert row["history"]==h and row["side"]==1-2*(len(h)%2) and row["arm"]==("PAID_PRIOR" if row["side"]==g["actor"] else "B32")
                        h=h+[row["move"]]
                    assert h==g["history"] and oracle.replay(h,7,4)[2]==g["winner"]
                    assert g["own_calls"]==sum(row["calls"] for row in g["rows"] if row["side"]==g["actor"])
                U=[g["actor"]*g["winner"]-PRICE*g["own_calls"] for g in gs]
                o=obs(r["observed103"]);x=feature(r["initial103"],j["seed"])
                records.append((j["family"],x,np.r_[U[1]-U[0],o]))
    fam=np.array([r[0] for r in records]);X=np.stack([r[1] for r in records]);Z=np.stack([r[2] for r in records]);cnt=C.Counter(fam)
    w=np.array([1/cnt[f] for f in fam]);families=sorted(cnt)
    scores=[]
    for i in range(3):
        hold=np.isin(fam,families[i::3]);a=Fit(fit_arrays(X[~hold],Z[~hold],w[~hold]))
        for j in np.flatnonzero(hold):
            p=a.pred(X[j],"FULL")
            for mode in ("DIFF","FULL"):
                pp=a.pred(X[j],mode,Z[j,1:]);d=float(Z[j,0]);m0=pp["m"];m1=pp["posterior"];buy=pp["gain"]>.02
                scores.append(dict(family=str(fam[j]),mode=mode,w=float(w[j]),actual=d,prior=m0,posterior=m1,gain=pp["gain"],buy=buy,
                    fixed_net=d*(m1>0)-.02,kg_net=(d*(m1>0)-.02)*buy,prior_net=d*(m0>0),mse_prior=(d-m0)**2,mse_post=(d-m1)**2))
    art=fit_arrays(X,Z,w);model=Fit(art)
    # Direct covariance calculation compared to compiled projection (both channels).
    maxerr=0.
    for x,z in zip(X,Z):
        mu=x@model.M;t=float(1+x@model.P@x)
        for mode,ids in (("DIFF",[2]),("FULL",[1,2])):
            cov=t*model.S;v=cov[np.ix_(ids,ids)];c=cov[ids,0]
            p=model.pred(x,mode,z[1:]);post=float(mu[0]+c@np.linalg.solve(v,z[ids]-mu[ids]))
            maxerr=max(maxerr,abs(post-p["posterior"]),abs(float(c@np.linalg.solve(v,c))-p["s2"]))
    assert maxerr<1e-12
    art.update(data_sha=sha(D/"CAL_LOCK103.json"),features=12,alpha=2,price=PRICE,target="PAID_PRIOR continuation vs B32; ordered b,r",covariance_prior=[1,.01,.01])
    write(D/"MODEL103.json",art)
    summary={}
    for mode in ("DIFF","FULL"):
        rr=[v for v in scores if v["mode"]==mode];den=sum(v["w"] for v in rr)
        summary[mode]={k:sum(v[k]*v["w"] for v in rr)/den for k in ("buy","gain","fixed_net","kg_net","prior_net","mse_prior","mse_post")}
    write(D/"FIT103.json",dict(pairs=len(records),families=len(families),folds=3,weight="1 per family",model_sha=sha(D/"MODEL103.json"),direct_max_error=maxerr,oof=summary,scope="Historical parent-aligned continuation data, not fresh arena evidence."))
    write(RUN/"OOF103.json",scores)
    print("FIT103",len(records),len(families),summary,flush=True)
def collect_all():
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context("spawn")) as ex:files=list(ex.map(collect,(41,101,211)))
    write(D/"CAL_LOCK103.json",dict(files=files,plan=sha(D/"CAL_PLAN103.json"),binary=sha(native.BIN)))
    print("CAL103",files,flush=True)
if __name__=="__main__":
    {"collect":collect_all,"fit":fit}[sys.argv[1]]()
