from checkpoint110 import *
import experiment110 as ex
import collections as C,statistics as st, math
PRICE=.01
FIXED=("SKIP","SEQ","Q0")
def avg(x):return sum(x)/len(x) if x else 0.
def labels(q):
    if not q["queries"]:return None
    qs=q["queries"];ts=q["tails"]
    if not all(t["terminal"] and not t["censor"] for t in ts.values()):return None
    out={}
    for a,z in qs.items():
        t=ts[str(z["move"])]
        out[a]=dict(Y=t["Y"],local=z["calls"],tail=t["own"],opp=t["opponent"],move=z["move"],calls=z["calls"]+t["own"],utility=t["Y"]-PRICE*(z["calls"]+t["own"]),steps=len(z["receipt"].get("seq110",{}).get("steps",[])))
    assert out["SAFE"]["move"]==out["SEQ"]["move"] and out["SAFE"]["calls"]<=out["SEQ"]["calls"]
    return dict(family=q["job"]["family"],role=q["role"],stratum=q["job"]["stratum"],arms=out)
def family_map(rows,arm,ref):
    fam=C.defaultdict(list)
    for r in rows:fam[r["family"]].append(r["arms"][arm]["utility"]-r["arms"][ref]["utility"])
    return {k:avg(v) for k,v in fam.items()}
def stats(rows,arm,refs=FIXED):
    out={}
    for ref in refs:
        x=family_map(rows,arm,ref)
        out[ref]=dict(mean=avg(list(x.values())),positive=sum(v>1e-12 for v in x.values()),negative=sum(v< -1e-12 for v in x.values()),families=x)
    return out
def select(rows,order):
    candidates=[]
    for i,a in enumerate(order):
        if a in FIXED:continue
        r=stats(rows,a)
        if all(x["mean"]>1e-12 and x["positive"]>=2 for x in r.values()):
            candidates.append((min(x["mean"] for x in r.values()),-i,a))
    if candidates:return max(candidates)[2]
    # Fixed comparators not eligible for adaptive promotion. Choose highest development utility.
    return max(FIXED,key=lambda a:(avg(list(family_map(rows,a,"SKIP").values())),-FIXED.index(a)))
def main():
    ex.lockcheck("DEVFREEZE110.json")
    qs=ex.load("DEV");rows=[r for q in qs if (r:=labels(q)) is not None]
    assert len(qs)==16 and rows
    order=read(D/"MUTATIONS110.json")["order"];fam=sorted({r["family"] for r in rows})
    nested=[]
    for f in fam:
        tr=[r for r in rows if r["family"]!=f];va=[r for r in rows if r["family"]==f];a=select(tr,order)
        for r in va:
            nested.append(dict(family=f,role=r["role"],selected=a,contrasts={b:r["arms"][a]["utility"]-r["arms"][b]["utility"] for b in FIXED}))
    def nstat(ref):
        g=C.defaultdict(list)
        for r in nested:g[r["family"]].append(r["contrasts"][ref])
        v={k:avg(x) for k,x in g.items()};return dict(mean=avg(list(v.values())),positive=sum(x>1e-12 for x in v.values()),families=v)
    ns={b:nstat(b) for b in FIXED};a=select(rows,order)
    admitted=a not in FIXED and all(v["mean"]>1e-12 and v["positive"]>=2 for v in ns.values())
    if not admitted:a=select(rows,list(FIXED))
    result={x:stats(rows,x,tuple(y for y in FIXED if y!=x)) for x in order}
    ag={}
    for x in order:
        rr=[r["arms"][x] for r in rows]
        ag[x]=dict(roles=len(rr),payoff=sum(r["Y"] for r in rr),root_calls=sum(r["local"] for r in rr),tail_calls=sum(r["tail"] for r in rr),opp_calls=sum(r["opp"] for r in rr),total_calls=sum(r["calls"] for r in rr),mean_utility=avg([r["utility"] for r in rr]),changed_vs_skip=sum(r["arms"][x]["move"]!=r["arms"]["SKIP"]["move"] for r in rows),same_as_seq=sum(r["arms"][x]["move"]==r["arms"]["SEQ"]["move"] for r in rows),steps=sum(r["steps"] for r in rr))
    # Dynamic-vs-myopic ablation and observed alias groups, no pooling of their evidence.
    aliases={}
    for x in order:
        sig=tuple((r["arms"][x]["move"],r["arms"][x]["calls"],r["arms"][x]["Y"]) for r in rows);aliases.setdefault(sig,[]).append(x)
    signal={x:min(v["mean"] for v in rs.values()) for x,rs in result.items()}
    write(D/"FIT110.json",dict(rows=rows,aggregates=ag,contrasts=result,nested=ns,nested_rows=nested,admitted=admitted,selected=a,aliases=list(aliases.values()),kg2_vs_kg1=stats(rows,"KG2",("KG1",)),kg3_vs_kg2=stats(rows,"KG3",("KG2",)),scope="paired actual terminal continuation utility; family-clustered; enriched design not population estimate"))
    write(D/"MODEL110.json",dict(mode=a,admitted=admitted,scope="selection from development only; no future outcome or oracle in runtime"))
    eid="110:dev:"+read(D/"DEVLOCK110.json")["sha256"];credit(eid,signal,len(fam))
    print("FIT",len(rows),len(fam),a,admitted,ns,flush=True)
if __name__=="__main__":main()
