"""Exploratory post-frozen-arena three-action controller; not promoted, not fresh evidence."""
from paths103 import *
import anchor103 as a
import native103, live95 as old
import gzip, math, collections as C

def pure_evsi(m,s):
    # Stable symmetric form: positive-part expectation minus max(m,0).
    if s==0:return 0.
    assert s>0 and math.isfinite(m) and math.isfinite(s)
    d=abs(m);z=d/s
    return max(0.,s*math.exp(-z*z/2)/math.sqrt(2*math.pi)-.5*d*math.erfc(z/math.sqrt(2)))

class ThreeWay(a.Policy):
    """Free b, free r, or pay <=2 calls; compare against the best free action."""
    def __init__(self,seed,model,mode="FULL",price=a.PRICE):
        super().__init__("THREEWAY_"+mode,seed,model)
        assert mode in ("FULL","DIFF") and price>=0
        self.mode=mode;self.price=price
    def initial(self,s):
        self.pair=s["pair"];b,r=self.pair;self.x=a.feature(s,self.seed)
        p=self.model.pred(self.x,self.mode);sd=math.sqrt(p["s2"])
        g=pure_evsi(p["m"],sd);cost=2*self.price
        # Upper bound from G(d,s)<=s/sqrt(2*pi), optional fast rejection.
        upper=sd/math.sqrt(2*math.pi)
        buy=upper>cost and g>cost
        self.trace.append(dict(pair=self.pair,buy=buy,pure_evsi=g,upper=upper,threshold=cost,**p))
        return dict(buy=True) if buy else dict(buy=False,move=r if p["m"]>0 else b)

def validate_math():
    import random
    rng=random.Random(103111);n=0;err=0.
    for _ in range(10000):
        m=rng.uniform(-3,3);sd=10**rng.uniform(-4,1)
        g=pure_evsi(m,sd)
        err=max(err,abs(g-(a.gain(m,sd)-max(m,0.))))
        assert 0<=g<=sd/math.sqrt(2*math.pi)+1e-15
        assert abs(g-pure_evsi(-m,sd))<1e-15
        n+=1
    assert err<1e-12 and pure_evsi(0.,0.)==0.
    return dict(cases=n,max_direct_abs_error=err)

def shadow():
    model=a.Fit(read(D/"MODEL103.json"));result={}
    for mode in ("FULL","DIFF"):
        c=C.Counter();maxg=0.;maxsd=0.;changes=[]
        # Frozen prospective anchor-prior visited states; shadow decisions only.
        for f in read(D/"NN_LOCK103.json")["files"]:
            assert sha(f["file"])==f["sha256"]
            for g in map(json.loads,gzip.open(f["file"],"rt")):
                if g["arm"]!="ANCH_PRIOR":continue
                for row in g["rows"]:
                    if row["arm"]!="ANCH_PRIOR":continue
                    rec=row["receipt"];s=rec.get("initial103")
                    if s is None:
                        c["bypass"]+=1;continue
                    p=ThreeWay(g["seed"],model,mode);choice=p.initial(s);t=p.trace[0]
                    c["eligible"]+=1;c["buys"]+=int(choice["buy"])
                    maxg=max(maxg,t["pure_evsi"]);maxsd=max(maxsd,math.sqrt(t["s2"]))
                    if not choice["buy"]:
                        c["same_free_choice"]+=int(choice["move"]==row["move"])
                    if choice.get("move")!=row["move"]:
                        changes.append(dict(seed=g["seed"],family=g["job"]["family"],h=row["history"],choice=choice))
        result[mode]=dict(counts=dict(c),max_evsi=maxg,max_sd=maxsd,differences=changes)
    return result

def smoke():
    model=a.Fit(read(D/"MODEL103.json"));ctx=old.nn_setup()
    plan=read(D/"CAL_PLAN103.json")["jobs"];rows=[]
    from arena103 import semantic
    for seed in (41,101,211):
        with native103.Native103(old.load_eval(seed)) as s:
            for j in [r for r in plan if r["seed"]==seed][:8]:
                h=j["history"]
                if old.outcome(h) is not None:continue
                prior=s.anchored(h,seed,ctx,a.Policy("ANCH_PRIOR",seed,model))
                for mode in ("FULL","DIFF"):
                    policy=ThreeWay(seed,model,mode)
                    result=s.anchored(h,seed,ctx,policy)
                    assert result["request101"]["anchor103"]
                    if result.get("anchor103"):
                        z=result["anchor103"]
                        assert z["physical_after"]-z["physical_before"]<=2
                        if not z["bought"]:
                            assert result["move"]==prior["move"] and semantic(result)==semantic(prior)
                    else:assert semantic(result)==semantic(prior)
                    rows.append(dict(seed=seed,h=h,mode=mode,prior_move=prior["move"],move=result["move"],
                                     prior_calls=prior["actual_nn"],calls=result["actual_nn"],trace=policy.trace))
    p=RUN/"THREEWAY_SMOKE103_RAW.json";write(p,rows)
    return dict(queries=len(rows),buy=sum(any(t.get("buy",False) for t in x["trace"]) for x in rows),
                same_move=sum(x["prior_move"]==x["move"] for x in rows),same_calls=sum(x["prior_calls"]==x["calls"] for x in rows),
                sha256=sha(p),raw=str(p))

if __name__=="__main__":
    z=dict(scope="Post-hoc exploratory mutation. No strength credit or change to frozen arms. Shadow states are not a new trial.",math=validate_math(),shadow=shadow(),smoke=smoke(),source=sha(Path(__file__)),model=sha(D/"MODEL103.json"))
    write(D/"THREEWAY103.json",z);print("THREEWAY103",z,flush=True)
