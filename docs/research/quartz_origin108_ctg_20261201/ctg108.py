"""Coherent finite empirical posterior over the joint one-intervention target."""
import math,collections
def predict(rows,config,context,price,local=False):
    if config is None:return dict(skip=False,mean=0.,support=0,score=0.,variance=0.)
    mode=config["mode"];risk=config["risk"];prior=config["shrink"]
    assert mode in ("global","cell","progress","joint") and prior>0 and price>=0
    filt=[r for r in rows if (mode not in ("cell","joint") or r["cell"]==context["cell"]) and (mode not in ("progress","joint") or r["progress"]==context["progress"])]
    cnt=collections.Counter(r["family"] for r in filt);n=len(cnt)
    # Each independent family has unit mass; zero reference atom provides shrinkage.
    zz=[(r["Y"],r["local"],0 if local else r["tail"]) for r in filt]+[(0,0,0)]
    p=[1/cnt[r["family"]]/(n+prior) for r in filt]+[prior/(n+prior)]
    q=(1.,-price,-price)
    mu=[sum(w*z[k] for w,z in zip(p,zz)) for k in range(3)]
    x=[sum(a*b for a,b in zip(q,z)) for z in zz]
    m=sum(a*b for a,b in zip(q,mu));var=sum(w*(z-m)**2 for w,z in zip(p,x))
    diag=sum(q[k]**2*sum(w*(z[k]-mu[k])**2 for w,z in zip(p,zz)) for k in range(3))
    assert abs(sum(p)-1)<1e-10 and abs(m-sum(w*z for w,z in zip(p,x)))<1e-10
    if risk=="mean":score=m
    elif risk in ("lcb","diag"):score=m-.5*math.sqrt((var if risk=="lcb" else diag)/(n+prior+1))
    elif risk=="ce":
        t=.5;z=[-v/t for v in x];mx=max(z);score=-t*(mx+math.log(sum(w*math.exp(v-mx) for w,v in zip(p,z))))
    else:raise ValueError(risk)
    return dict(skip=n>=2 and score>1e-12,mean=m,support=n,score=score,variance=var,mean_vector=mu,diag=diag)
def mask(rows,config,progress,price):
    return sum((not predict(rows,config,dict(cell=c,progress=progress),price)["skip"])<<c for c in range(4))
