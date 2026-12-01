from checkpoint109 import *
import paid109 as p,experiment109 as ex,math,collections as C,statistics as st
def avg(v):
    return sum(v)/len(v) if v else 0.
def predictions(rows,train,cfg):
    tr=[r for r in train if r["certificate"] is None]
    mask=p.mask(tr,cfg)
    out=[]
    for r in rows:
        buy=p.select(r,cfg["feature"],mask) if cfg else False
        a=p.atoms(tr,cfg,p.cell(r,cfg["feature"])) if cfg else None
        out.append(dict(family=r["family"],stratum=r["stratum"],gain=p.gain(r,buy),seq=p.benefit(r),buy=buy,certificate=r["certificate"],changed=r["changed"],pred_change=a["pchange"] if a else None,pred_net=a["mean"] if a else None))
    return out
def fm(rows,field):
    g=C.defaultdict(list)
    for r in rows:g[r["family"]].append(r[field])
    return {k:avg(v) for k,v in g.items()}
def score(out):
    a,b=fm(out,"gain"),fm(out,"seq");n=len(a)
    return dict(adaptive=avg(list(a.values())),seq=avg(list(b.values())),skip=0.,vs_seq=avg([a[k]-b[k] for k in a]),vs_skip=avg(list(a.values())),wins_seq=sum(a[k]>b[k]+1e-12 for k in a),wins_skip=sum(a[k]>1e-12 for k in a),families=n,buys=sum(r["buy"] for r in out),change_brier=avg([(r["pred_change"]-r["changed"])**2 for r in out if r["pred_change"] is not None and r["certificate"] is None]))
def oof(fresh,hist,cfg):
    out=[]
    for f in sorted({r["family"] for r in fresh}):
        va=[r for r in fresh if r["family"]==f];tr=hist+[r for r in fresh if r["family"]!=f]
        out+=predictions(va,tr,cfg)
    return out
def good(s):return min(s["vs_seq"],s["vs_skip"])>1e-12 and min(s["wins_seq"],s["wins_skip"])>=2
def choose(fresh,hist,configs):
    cand=[]
    for i,c in enumerate(configs):
        s=score(oof(fresh,hist,c))
        if good(s):cand.append((min(s["vs_seq"],s["vs_skip"]),-i,c,s))
    return max(cand,key=lambda x:x[:2])[2] if cand else None
def update_weights(results,eid):
    w=read(D/"MATHHARNESS109.json");pr=w["paid109_proposal"];assert eid not in pr["evidence_ids"]
    before=pr["masses"].copy()
    for k,s in results.items():
        n=s["families"];effect=min(s["vs_seq"],s["vs_skip"]);credit=max(-1.,min(1.,effect/.1*n/(n+8)))
        pr["masses"][k]*=math.exp(credit)
    pr["evidence_ids"].append(eid);pr.setdefault("updates",[]).append(dict(evidence=eid,prior=before,signals=results,rule="family out-of-fold min contrast vs both fixed arms; clipped log update; proposal only"))
    write(D/"MATHHARNESS109.json",w)
def main():
    hist=read(D/"HISTORICAL109.json")["rows"];qs=ex.get_dev();fresh=[p.extract(q) for q in qs];fresh=[r for r in fresh if r is not None]
    assert set(r["family"] for r in hist).isdisjoint(r["family"] for r in fresh)
    for q in qs:
        if q.get("label"):
            a,b=q["seq"],q["skip"];ex.rt.paircheck(ex.LANE,a,b)
            for t in q["tails"].values():
                assert t["own"]==sum(z["calls"] for z in t["rows"] if z["side"]==q["actor"])
            if q["seq"]["move"]==q["skip"]["move"]:assert q["label"]["tail"]==q["label"]["Y"]==0
    configs=read(D/"MUTATIONS109.json")["selected"]
    results={c["key"]:score(oof(fresh,hist,c)) for c in configs}
    nested=[]
    for f in sorted({r["family"] for r in fresh}):
        train=[r for r in fresh if r["family"]!=f];val=[r for r in fresh if r["family"]==f]
        c=choose(train,hist,configs);nested+=predictions(val,hist+train,c)
    nested_s=score(nested);best=choose(fresh,hist,configs)
    admitted=best is not None and good(nested_s)
    c=best if admitted else None
    runtime=dict(feature=c["feature"] if c else "global",buy_mask=p.mask([r for r in hist+fresh if r["certificate"] is None],c))
    write(D/"MODEL109.json",dict(config=c,runtime=runtime,admitted=admitted,scope="Candidate admitted only after nested development contrast vs BOTH fixed arms; otherwise certificate-only/SKIP fallback; prospective arena frozen."))
    strata={}
    for st_ in ("representative","conditional"):
        rs=[r for r in fresh if r["stratum"]==st_];strata[st_]=dict(n=len(rs),changed=sum(r["changed"] for r in rs),seq=avg([p.benefit(r) for r in rs]),oracle=avg([max(0,p.benefit(r)) for r in rs]))
    write(D/"FIT109.json",dict(fresh=fresh,history=hist,results=results,nested=nested_s,nested_rows=nested,best=best,admitted=admitted,strata=strata,scope="enriched strata not natural occupancy; family-weighted CV; independent prospective games required"))
    update_weights(results,"109:dev:"+read(D/"DEVLOCK109.json")["sha256"])
    print("FIT",len(fresh),nested_s,best,admitted,runtime,flush=True)
if __name__=="__main__":main()
