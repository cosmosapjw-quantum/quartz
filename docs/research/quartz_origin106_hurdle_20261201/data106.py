"""Immutable parent-aligned samples, no duplicated 105 labels."""
from paths106 import *
import numpy as np, gzip, collections, math
import anchor103 as parent
PRICE=.01
def inputs():
    z=read(D/"SOURCE106.json")
    for f,h in z["files"].items():assert sha(f)==h,f
    return z
def feature(s,seed,b,r):
    p={m:v for m,n,w,v in s["edges"]};g=dict(s["geometry"]);h=s["history"]
    assert b!=r and b in s["safe"] and r in s["safe"]
    safe=[p[a] for a in s["safe"]];ss=sum(safe)
    entropy=-sum(x/ss*math.log(max(x/ss,1e-300)) for x in safe)/max(1.,math.log(len(safe))) if ss else 0.
    q=dict(s,pair=[b,r]);core=parent.feature(q,seed)[1:].tolist()
    fish=[math.sqrt(max(p[r],0))-math.sqrt(max(p[b],0)),entropy,ss,len(safe)/49.]
    paid=[x/4. for x in list(g[b][:6])+list(g[r][:6])]
    interaction=[core[4]*x for x in core[5:]]+[core[0]*x for x in core[5:]]
    return dict(CORE=core,FISH=core+fish,PAID_ALL=core+fish+paid,INTERACTION=core+fish+interaction)
def record(s,job,b,r,gs,o=None):
    ys=[x["actor"]*x["winner"] for x in gs];cs=[x["own_calls"] for x in gs]
    return dict(family=job["family"],seed=job["seed"],h=job["history"],b=b,r=r,X=feature(s,job["seed"],b,r),W=ys[1]-ys[0],K=cs[1]-cs[0],O=o)
def modes(a):return [(a[0]+a[1])/math.sqrt(2),(a[1]-a[0])/math.sqrt(2)]
def load():
    inputs();rows={};o2={}
    for f in read(P103/"CAL_LOCK103.json")["files"]:
        assert sha(f["file"])==f["sha256"]
        for q in map(json.loads,gzip.open(f["file"],"rt")):
            if "continuations" not in q:continue
            j=q["job"];r=q["receipt"];z=r["anchor103"];b,c=z["pair"]
            k=j["seed"],tuple(j["history"])
            assert k not in rows
            rows[k]=record(r["initial103"],j,b,c,q["continuations"],modes([v["root_return"] for v in z["visits"]]))
    for f in read(P105/"LOCK105.json")["files"]:
        assert sha(f["file"])==f["sha256"]
        for q in map(json.loads,gzip.open(f["file"],"rt")):
            j=q["job"];k=j["seed"],tuple(j["history"]);r=rows[k];z=q["receipt"]["anchor103"]
            assert [r["b"],r["r"]]==j["pair"] and q["target"]["D"]==r["W"]-PRICE*r["K"]
            assert r["O"]==modes([v["root_return"] for v in z["visits"]])
            o2[k]=dict(r,O=r["O"]+modes([v["root_return"] for v in z["replies105"]]))
    assert len(rows)==260 and len(o2)==93 and len({r["family"] for r in o2.values()})==93
    return list(rows.values()),list(o2.values())
def candidate(s,b):
    bd={a:(l,u) for a,l,u in s["bounds"]};p={m:v for m,n,w,v in s["edges"]};g=dict(s["geometry"])
    eligible=[m for m in s["safe"] if bd[m][0]<bd[m][1] and bd[m][1]>-1]
    if b not in eligible:return None
    other=[m for m in eligible if m!=b]
    if not other:return None
    r=max(other,key=lambda a:(p[a],-a))
    other=[m for m in other if m!=r]
    if not other:return [b,r]
    def key(a):
        v=g[a];return (v[0],-v[3],v[2],-v[5],v[1]-v[4],p[a],-a)
    return [b,r,max(other,key=key)]
if __name__=="__main__":
    a,b=load()
    write(D/"INTAKE106.json",dict(historic=len(a),families=len({r["family"] for r in a}),matched=len(b),matched_families=len({r["family"] for r in b}),payoff_hist=dict(collections.Counter(r["W"] for r in a)),payoff_matched=dict(collections.Counter(r["W"] for r in b)),source=sha(D/"SOURCE106.json"),scope="260 old, 93 matched subset only"))
    print("INTAKE106",read(D/"INTAKE106.json"),flush=True)
