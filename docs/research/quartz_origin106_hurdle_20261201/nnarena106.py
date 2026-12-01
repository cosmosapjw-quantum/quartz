"""Fresh same-evaluator exploratory games; immutable game identities."""
from paths106 import *
import runtime106 as rt,live95 as old
import collections as C,random,gzip,math,statistics as st
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
def check():
    for p,h in read(D/"ARENA_FREEZE106.json")["files"].items():assert sha(p)==h,p
def game(s,j,seed,color,arm,ctx,m,models):
    h=j["opening"].copy();rows=[];start=s.ev.rows
    while old.outcome(h) is None:
        side=1-2*(len(h)%2);a=arm if side==color else "B32"
        r=rt.move(s,h,a,seed,ctx,m,models);r["side"]=side
        assert r["history"]==h and r["move"] not in h
        rows.append(r);h.append(r["move"])
    assert s.ev.rows-start==sum(r["calls"] for r in rows)
    return dict(job=j,seed=seed,color=color,arm=arm,history=h,winner=old.outcome(h),rows=rows)
def worker(seed):
    check();p=read(D/"NNPLAN106.json");_,m,_=old.load();ctx=old.nn_setup();models=rt.models()
    path=RUN/f"NN106_{seed}.jsonl.gz";tmp=Path(str(path)+".partial");assert not path.exists() and not tmp.exists()
    ct=C.Counter()
    with rt.Native(old.load_eval(seed)) as s,gzip.open(tmp,"wt",compresslevel=3) as out:
        for j in p["arena"]:
            turns=[("B32",1)]+[(a,c) for a in rt.ARMS for c in j["color_order"]]
            random.Random(j["id"]+seed*100+106).shuffle(turns)
            for arm,c in turns:
                g=game(s,j,seed,c,arm,ctx,m,models)
                out.write(json.dumps(g,separators=(",",":"),allow_nan=False)+"\n");out.flush()
                ct.update(games=1,moves=len(g["rows"]),calls=sum(r["calls"] for r in g["rows"]))
        assert s.ev.rows==s.checked==ct["calls"]
    tmp.rename(path);return dict(seed=seed,file=str(path),sha256=sha(path),counts=dict(ct))
def run():
    check()
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context("spawn")) as ex:files=list(ex.map(worker,(41,101,211)))
    ct=C.Counter()
    for f in files:ct.update(f["counts"])
    assert ct["games"]==168
    write(D/"NN_LOCK106.json",dict(files=files,counts=dict(ct),freeze=sha(D/"ARENA_FREEZE106.json")))
    print("NN106",dict(ct),flush=True)
def audit():
    check();p=read(D/"NNPLAN106.json");models=rt.models();lk=read(D/"NN_LOCK106.json")
    from audit_main100 import replay,play_one
    from data106 import candidate,feature
    import numpy as np
    data={};ct=C.Counter();events=C.Counter()
    for f in lk["files"]:
        assert sha(f["file"])==f["sha256"];local=C.Counter()
        for g in map(json.loads,gzip.open(f["file"],"rt")):
            j=g["job"];assert j==p["arena"][j["id"]]
            seed=g["seed"];arm=g["arm"];c=g["color"];key=(j["id"],seed,arm,c)
            assert key not in data
            b,h,w=replay(j["opening"],7,4)
            for r in g["rows"]:
                side=1-2*(len(h)%2);a=arm if side==c else "B32";assert w is None and r["history"]==h and r["side"]==side and r["arm"]==a
                rec=r["receipt"];assert rec["history"]==h and r["calls"]==rec["physical_nn"]
                cr=rec["cache_receipt"];keys=[tuple(x[:3])+ (tuple(x[3]),) for x in cr["keys"]]
                seen=set();hits=[]
                for i,k in enumerate(keys):
                    if k in seen:hits.append(i)
                    seen.add(k)
                assert len(seen)==r["calls"] and hits==cr["hit_indices"]
                if a!="B32":
                    z=r["controller106"];want=rec["move"];tr=rec.get("readout101",{}).get("trace",[])
                    if tr and tr[-1]["k"]==0 and not tr[-1]["go"]:
                        snap=rec["prefix87"]["trace"][-1];cs=candidate(snap,want)
                    else:cs=None
                    assert z["eligible"]==bool(cs)
                    if cs and a!="PAID_PRIOR":
                        # Independently contract the empirical weights and class costs.
                        m=models[a];opts=[]
                        for q in (cs[1:] if a=="HURDLE_T" else cs[1:2]):
                            x=np.array(feature(snap,seed,cs[0],q)[m.f]);ds=np.mean((m.X-(x-m.mu)/m.sd)**2,axis=1)
                            ww=m.fw*np.exp(-.5*ds/m.cfg["T"]);n=ww@m.one
                            pp=(n+m.cfg["alpha"])/(n.sum()+5*m.cfg["alpha"])
                            cost=((ww*m.K)@m.one+2*m.cg)/(n+2);u=np.arange(-2,3)-.01*cost;mean=float(pp@u)
                            v=max(0.,float(pp@(u*u))-mean*mean)/(n.sum()+5*m.cfg["alpha"]+1)
                            risk=m.cfg["risk"]
                            if risk=="MEAN":qscore=mean
                            elif risk=="NET_LCB":qscore=mean-.5*math.sqrt(v)
                            elif risk=="DIAG_LCB":qscore=mean-.5*math.sqrt(float((pp*(1-pp))@(u*u))/(n.sum()+5*m.cfg["alpha"]+1))
                            else:qscore=-2*math.log(float(pp@np.exp(-u/2.)))
                            opts.append((qscore,-q))
                        best=max(opts);want=-best[1] if best[0]>1e-14 else cs[0]
                    assert z["chosen"]==want==r["move"] and z["parent"]==rec["move"]
                    events[a+":eligible"]+=bool(cs);events[a+":switch"]+=r["move"]!=rec["move"]
                else:assert r["move"]==rec.get("move",r["move"])
                w=play_one(b,h,r["move"],7,4)
            assert h==g["history"] and w==g["winner"] and w is not None
            own=sum(r["calls"] for r in g["rows"] if r["side"]==c)
            cost=sum(r["cpu_ns"] for r in g["rows"] if r["side"]==c)
            control=sum(r.get("controller_cpu_ns",0) for r in g["rows"] if r["side"]==c)
            data[key]=dict(Y=c*w,calls=own,net=c*w-.01*own,history=h,cpu_ns=cost,controller_cpu_ns=control)
            local.update(games=1,moves=len(g["rows"]),calls=sum(r["calls"] for r in g["rows"]))
        assert dict(local)==f["counts"];ct.update(local)
    assert len(data)==168 and dict(ct)==lk["counts"]
    arms={};family={}
    for a in rt.ARMS:
        rows=[v for k,v in data.items() if k[2]==a]
        assert len(rows)==48
        arms[a]=dict(games=len(rows),W=sum(v["Y"]==1 for v in rows),D=sum(v["Y"]==0 for v in rows),L=sum(v["Y"]==-1 for v in rows),score=st.mean((v["Y"]+1)/2 for v in rows),calls_game=st.mean(v["calls"] for v in rows),net=st.mean(v["net"] for v in rows),cpu_ms_game=st.mean(v["cpu_ns"] for v in rows)/1e6,controller_ms_game=st.mean(v["controller_cpu_ns"] for v in rows)/1e6)
        family[a]=[dict(family=j["family"],**{q:st.mean(data[j["id"],s,a,c][q] for s in (41,101,211) for c in (-1,1)) for q in ("Y","calls","net")}) for j in p["arena"]]
    diff={}
    for a in rt.ARMS[1:]:
        v=[data[j["id"],s,a,c]["history"]==data[j["id"],s,"PAID_PRIOR",c]["history"] for j in p["arena"] for s in (41,101,211) for c in (-1,1)]
        d=[x["net"]-y["net"] for x,y in zip(family[a],family["PAID_PRIOR"])]
        rng=random.Random(10608);samples=sorted(st.mean(rng.choices(d,k=len(d))) for _ in range(8192))
        diff[a]=dict(equal_history=sum(v),pairs=len(v),mean=st.mean(d),family_delta=d,bootstrap95=[samples[204],samples[7987]])
    write(D/"NN_AUDIT106.json",dict(counts=dict(ct),arms=arms,families=family,contrasts=diff,events=dict(events),lock=sha(D/"NN_LOCK106.json"),scope="Eight new family, same evaluator, exploratory; not P2/confirmation. Family bootstrap empirical support."))
    print("NN_AUDIT106",arms,diff,dict(events),flush=True)
if __name__=="__main__":{"run":run,"audit":audit}[sys.argv[1]]()
