"""One-decision intervention and prospective full-policy games."""
from paths108 import *
import runtime108 as rt, collections as C, gzip, random, time
def lockcheck(n):
    for p,h in read(D/n)["files"].items():assert sha(p)==h,p
def tail(s,j,h,actor,arm="SEQ",models=None):
    h=h.copy();rows=[]
    while True:
        side,term,censor,w=s.status(h,j)
        if term or censor:break
        z=s.move(h,j,arm if side==actor else "BASE",models=models)
        assert z["history"]==h and z["side"]==side
        rows.append(z);h.append(z["move"])
    return dict(history=h,rows=rows,terminal=term,censor=censor,Y=s.payoff(w,actor) if term else None,own=sum(z["calls"] for z in rows if z["side"]==actor),opponent=sum(z["calls"] for z in rows if z["side"]!=actor))
def devone(s,j):
    h=s.opening(j);actor=s.status(h,j)[0];scan=[];seq=None
    for k in range(6 if j["stratum"]=="conditional" else 1):
        side,term,censor,_=s.status(h,j)
        if term or censor:break
        assert side==actor
        a=s.move(h,j,"SEQ");scan.append(a)
        if j["stratum"]=="representative" or rt.expose(a):
            seq=a;break
        h.append(a["move"])
        side,term,censor,_=s.status(h,j)
        if term or censor:break
        assert side!=actor
        z=s.move(h,j,"BASE");scan.append(z);h.append(z["move"])
    q=dict(job=j,actor=actor,scan=scan,selected=seq is not None)
    if seq is None:return q
    b=s.move(h,j,"SKIP");rt.paircheck(s.lane,seq,b)
    a=seq["move"];c=b["move"];tails={}
    for m in dict.fromkeys((a,c)):
        tails[str(m)]=tail(s,j,h+[m],actor)
    q.update(root=h.copy(),seq=seq,skip=b,exposed=rt.expose(seq),tails=tails,suffix_reused=a==c)
    x,y=tails[str(a)],tails[str(c)]
    if x["terminal"] and y["terminal"]:
        q["label"]=dict(family=j["family"],stratum=j["stratum"],cell=seq["context"]["cell"],progress=seq["context"]["progress"],Y=y["Y"]-x["Y"],local=b["calls"]-seq["calls"],tail=y["own"]-x["own"],exposed=q["exposed"],changed=a!=c)
    else:q["label"]=None
    return q
def devcounts(q):
    ct=C.Counter(families=1,selected=int(q["selected"]),scan_queries=len(q["scan"]),scan_calls=sum(z["calls"] for z in q["scan"]))
    if not q["selected"]:return ct
    ct.update(exposed=int(q["exposed"]),paired_queries=1,paired_calls=q["skip"]["calls"],tail_runs=len(q["tails"]),tail_moves=sum(len(t["rows"]) for t in q["tails"].values()),tail_own_calls=sum(t["own"] for t in q["tails"].values()),tail_opponent_calls=sum(t["opponent"] for t in q["tails"].values()),reused=int(q["suffix_reused"]),complete=int(q["label"] is not None),changed=int(not q["suffix_reused"]))
    return ct
def run_dev(lane):
    lockcheck("DEV_FREEZE108.json");p=RUN/f"DEV108_{lane}.jsonl.gz";tmp=Path(str(p)+".partial")
    assert not p.exists() and not tmp.exists();ct=C.Counter()
    with rt.Session(lane,"dev/"+lane) as s,gzip.open(tmp,"wt",compresslevel=3) as f:
        for j in rt.plan(lane)[:8]:
            q=devone(s,j);ct.update(devcounts(q));f.write(json.dumps(q,separators=(",",":"),allow_nan=False)+"\n");f.flush()
            print(lane,j["id"],q.get("label"),"scan",len(q["scan"]),flush=True)
    tmp.rename(p);write(D/f"DEVLOCK108_{lane}.json",dict(lane=lane,file=str(p),sha256=sha(p),counts=dict(ct),freeze=sha(D/"DEV_FREEZE108.json")))
    print("DEV_DONE",lane,dict(ct),flush=True)
def arenaone(s,j,actor,arm,models):
    x=tail(s,j,s.opening(j),actor,arm,models)
    x.update(job=j,actor=actor,arm=arm);return x
def run_arena(lane):
    lockcheck("ARENA_FREEZE108.json");models=read(D/"MODELS108.json");p=RUN/f"ARENA108_{lane}.jsonl.gz";tmp=Path(str(p)+".partial")
    assert not p.exists() and not tmp.exists();ct=C.Counter()
    with rt.Session(lane,"arena/"+lane) as s,gzip.open(tmp,"wt",compresslevel=3) as f:
        for j in rt.plan(lane)[8:]:
            actor=s.status(s.opening(j),j)[0];other=-actor if lane=="rapfi" else 1-actor
            jobs=[("BASE",actor)]+[(a,c) for a in ("SEQ","SKIP","CTG") for c in (actor,other)]
            random.Random(j["seed"]+108).shuffle(jobs)
            for arm,c in jobs:
                g=arenaone(s,j,c,arm,models);f.write(json.dumps(g,separators=(",",":"),allow_nan=False)+"\n");f.flush()
                ct.update(games=1,moves=len(g["rows"]),calls=g["own"]+g["opponent"],terminal=int(g["terminal"]),censored=int(not g["terminal"]))
            print("ARENA_FAMILY",lane,j["id"],dict(ct),flush=True)
    tmp.rename(p);write(D/f"ARENALOCK108_{lane}.json",dict(lane=lane,file=str(p),sha256=sha(p),counts=dict(ct),freeze=sha(D/"ARENA_FREEZE108.json")))
    print("ARENA_DONE",lane,dict(ct),flush=True)
if __name__=="__main__":{"dev":run_dev,"arena":run_arena}[sys.argv[1]](sys.argv[2])
