"""Paid-root metacontroller, independent Python reference. Benefits are SEQ minus SKIP."""
import math, collections, itertools
FEATURES=("global","qsign","vote","gap","joint","legal","entropy")
PRICE=.01
def intervals(n,w,d):
    assert n>=0 and abs(w)<=n+1e-10 and 0<=d<=1
    def retained(s):
        return max(-1.,min(1.,(s-w)/2 if d==0 else s/(n+2) if d==1 else (d*w+(s-w))/(d*n+2)))
    return retained((w-1)-1),retained((w+1)+1)
def stats(root,b,r):
    m={e["move"]:(e["n"],e["w"]) for e in root["edges"]}
    return m.get(b,(0,0.)),m.get(r,(0,0.))
def features(old,legal):
    (n,w),(k,v)=old
    x=w/n if n else 0.; y=v/k if k else 0.
    p=n/(n+k) if n+k else .5
    ent=-(p*math.log(p) if p else 0)-((1-p)*math.log(1-p) if p<1 else 0)
    q=int(y>x); vote=int(n>=2*k)
    return dict(global_=0,qsign=q,vote=vote,gap=int(x-y>=.25),joint=q+2*vote,legal=int(legal<=16),entropy=int(ent>=.5))
def cert(old,d,gd=1.):
    # Respect original SEQ guard first, even if a different discount.
    (n,w),(k,v)=old
    if (gd*w-2)/(gd*n+2)-(gd*v+2)/(gd*k+2)>1e-10:return 0,"legacy_guard"
    a,b=intervals(n,w,d),intervals(k,v,d)
    if a[0]>=b[1]:return 0,"exact"
    if b[0]>a[1]:return 1,"exact"
    return None,"uncertain"
def cell(row,feature):
    return row["features"]["global_" if feature=="global" else feature]
def atoms(rows,cfg,x):
    sub=[r for r in rows if cell(r,cfg["feature"])==x]
    cnt=collections.Counter(r["family"] for r in sub);n=len(cnt);a=cfg["shrink"]
    ws=[1/cnt[r["family"]]/(n+a) for r in sub]
    vals=[-r["Y"]+PRICE*(r["local"]+r["tail"]) for r in sub]
    # Since labels = SKIP minus SEQ, U_SEQ-U_SKIP = -Y + price*(local+tail).
    # Zero pseudo-family preserves joint moments and avoids zero-probability cells.
    p=ws+[a/(n+a)];v=vals+[0.]
    mu=sum(w*z for w,z in zip(p,v))
    pc=sum(w for w,r in zip(ws,sub) if r["changed"])
    loc=sum(w*(-PRICE*(-r["local"])) for w,r in zip(ws,sub))
    cond=sum(w*(-r["Y"]+PRICE*r["tail"]) for w,r in zip(ws,sub) if r["changed"])/pc if pc else 0.
    assert abs(mu-(loc+pc*cond))<1e-9
    var=sum(w*(z-mu)**2 for w,z in zip(p,v))
    if cfg["risk"]=="mean":score=mu
    elif cfg["risk"]=="lcb":score=mu-.5*math.sqrt(var/(n+a+1))
    elif cfg["risk"]=="ce":
        t=.5;z=[-i/t for i in v];mx=max(z);score=-t*(mx+math.log(sum(w*math.exp(j-mx) for w,j in zip(p,z))))
    else:raise ValueError(cfg)
    return dict(n=n,mean=mu,score=score,pchange=pc,conditional=cond,local=loc,buy=n>=2 and score>1e-12)
def mask(rows,cfg):
    if cfg is None:return 0
    return sum(int(atoms(rows,cfg,i)["buy"])<<i for i in range(4))
def select(rows,feature,mask_):
    return bool(mask_&(1<<cell(rows,feature)))
def benefit(r):
    return -r["Y"]+PRICE*(r["local"]+r["tail"])
def gain(r,buy):
    if r["certificate"] is not None:
        # Exact incumbent = SKIP; exact rival = SEQ move without local purchase cost.
        return 0. if r["certificate"]==0 else benefit(r)-PRICE*r["local"]
    return benefit(r)*int(buy)
def extract(q):
    if not q.get("label"):return None
    a=q["seq"];z=a["receipt"].get("resident100");r=a["receipt"].get("root")
    if not z or not r:return None
    b,c=z["incumbent"],z["rival"];old=stats(r,b,c)
    assert [list(t) for t in old]==z["old"]
    d=z["delta"];cidx,reason=cert(old,d,z.get("guard_delta",d))
    if cidx is not None:assert a["move"]==[b,c][cidx]
    l=q["label"].copy();l.update(features=features(old,len(r["candidates"])),certificate=cidx,reason=reason,old=old,delta=d)
    assert l["changed"] or (l["Y"]==0 and l["tail"]==0)
    assert l["local"]<=0
    return l
def evaluate(rows,cfg):
    vals=[]
    for r in rows:
        tr=[x for x in rows if x["family"]!=r["family"] and x["certificate"] is None]
        buy=select(r,cfg["feature"],mask(tr,cfg)) if cfg else False
        vals.append((r["family"],gain(r,buy),benefit(r),int(buy),r["stratum"]))
    return vals
def mean_family(vals,col):
    d=collections.defaultdict(list)
    for v in vals:d[v[0]].append(v[col])
    return sum(sum(x)/len(x) for x in d.values())/len(d) if d else 0.
def assess(rows,cfg):
    vals=evaluate(rows,cfg)
    return dict(adaptive=mean_family(vals,1),seq=mean_family(vals,2),skip=0.,buys=sum(x[3] for x in vals),families=len({x[0] for x in vals}))
