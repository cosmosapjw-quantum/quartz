"""A distribution-free *conditional moment* certificate, not a model calibration claim."""
from paths103 import *
import math,random,gzip
def bound(m,v):
    assert math.isfinite(m) and math.isfinite(v) and v>=0
    d=abs(m)
    if v==0:return 0.
    return .5*v/(math.hypot(d,math.sqrt(v))+d)
def reject(m,v_upper,price):
    # Upper bound for variance of posterior mean; not payoff variance.
    assert price>=0 and v_upper>=0
    return v_upper<=4*price*(price+abs(m))
def main():
    rng=random.Random(1030417);maxerr=0.;n=0
    for _ in range(20000):
        # arbitrary finite posterior-mean distribution
        N=rng.randrange(2,12);xs=[rng.uniform(-5,5) for _ in range(N)]
        w=[rng.expovariate(1) for _ in xs];tot=sum(w);w=[x/tot for x in w]
        m=sum(a*x for a,x in zip(w,xs));v=sum(a*(x-m)**2 for a,x in zip(w,xs))
        g=sum(a*max(x,0) for a,x in zip(w,xs))-max(m,0)
        b=bound(m,v);assert -2e-15<=g<=b+2e-15
        k=rng.uniform(0,1)
        if reject(m,v,k):assert g<=k+2e-15
        maxerr=max(maxerr,max(0,g-b));n+=1
    # Tightness distribution: posterior means +/-sqrt(m²+v), probabilities given by their mean.
    for _ in range(2000):
        m=rng.uniform(-4,4);v=10**rng.uniform(-6,2);a=math.hypot(m,math.sqrt(v));p=.5*(1+m/a)
        g=p*a-max(m,0);maxerr=max(maxerr,abs(g-bound(m,v)))
        assert math.isclose(g,bound(m,v),rel_tol=1e-7,abs_tol=2e-15)
    # Reuse the frozen actual ANCH_PRIOR path. The fitted variance is diagnostic,
    # not a certified upper bound on the true environment.
    from anchor103 import Fit,feature
    model=Fit(read(D/"MODEL103.json"));modes={}
    for mode in ("DIFF","FULL"):
        nroot=0;nreject=0;maxb=0.;maxv=0.
        for f in read(D/"NN_LOCK103.json")["files"]:
            assert sha(f["file"])==f["sha256"]
            for g in map(json.loads,gzip.open(f["file"],"rt")):
                if g["arm"]!="ANCH_PRIOR":continue
                for row in g["rows"]:
                    if row["arm"]!="ANCH_PRIOR" or row["receipt"].get("initial103") is None:continue
                    pred=model.pred(feature(row["receipt"]["initial103"],g["seed"]),mode)
                    m,v=pred["m"],pred["s2"];nroot+=1;maxv=max(maxv,v)
                    maxb=max(maxb,bound(m,v));nreject+=reject(m,v,.02)
        modes[mode]=dict(roots=nroot,reject_using_working_moments=nreject,max_bound=maxb,max_variance=maxv)
    write(D/"EVSI_BOUND103.json",dict(finite_distributions=n,tightness_cases=2000,max_abs_error=maxerr,modes=modes,
         source=sha(Path(__file__)),scope="No distribution assumption in theorem; fitted variance is not a true certified bound. Retrospective diagnostic, no independent observations."))
    print("EVSI_BOUND103",modes,flush=True)
if __name__=="__main__":main()
