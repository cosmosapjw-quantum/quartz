"""Fresh same-evaluator games and independent raw receipt/statistical replay."""
from paths103 import *
import anchor103 as a, native103, live95 as old
import gzip, math, time, random, collections as C, copy
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import audit_main100 as oracle, audit_main101 as legacy
def inputs():
    p=read(D/"NN_PLAN103.json");_,m,_=old.load()
    assert p["nn_arms"]==list(a.ARMS)
    for x in p["models"].values():assert sha(x["path"])==x["sha256"]
    return p,m,a.Fit(read(D/"MODEL103.json"))
def semantic(r):
    return {k:v for k,v in r.items() if k not in ("whole_ns","proof_ns","cpu_ns","wall_ns","wire_bytes","request_bytes","request101","anchor103","initial103","observed103","choice103","model103")}
def smoke():
    rows=[];ctx=old.nn_setup();plan=read(D/"CAL_PLAN103.json")["jobs"]
    # fixed selection: first 8 per checkpoint plus explicit proof fixture, no fresh opening exposure.
    for seed in (41,101,211):
        with native103.Native103(old.load_eval(seed),bin=a.OLD) as baseline,native103.Native103(old.load_eval(seed)) as s:
            hs=[j["history"] for j in plan if j["seed"]==seed][:8]+[[0,7,1,8,2,15]]
            for h in hs:
                if old.outcome(h) is not None:continue
                parent=baseline.paid(h,seed,"PAID_PRIOR",ctx,audit=True)
                new=s.anchored(h,seed,ctx,a.Policy("STOP",seed))
                assert semantic(parent)==semantic(new),(h,seed,[k for k in semantic(parent) if semantic(parent)[k]!=semantic(new).get(k)])
                buy=s.anchored(h,seed,ctx,a.Policy("COLLECT",seed))
                z=buy.get("anchor103")
                assert buy["move"]==parent["move"]
                if z:
                    assert buy["actual_nn"]==parent["actual_nn"]+sum(v["physical"] for v in z["visits"])<=parent["actual_nn"]+2
                    assert z["bought"] and z["pair"][0]==parent["move"]
                else:assert semantic(parent)==semantic(buy)
                rows.append(dict(seed=seed,history=h,parent=parent,stop=new,forced=buy))
    path=RUN/"SMOKE103.json"
    write(path,rows)
    write(D/"SMOKE103.json",dict(roots=len(rows),matched_no_buy=len(rows),bought=sum("anchor103" in x["forced"] for x in rows),raw=str(path),sha256=sha(path),old_binary=sha(a.OLD),new_binary=sha(native103.BIN)))
    print("SMOKE103",read(D/"SMOKE103.json"),flush=True)
def freeze():
    p,m,model=inputs()
    files={D/n for n in ("NN_PLAN103.json","NN_FAMILY_EXCLUSION103.json","MODEL103.json","FIT103.json","CAL_LOCK103.json","arena103.py","anchor103.py","native103.py","paths103.py","CODE_CONTRACT103.md","SMOKE103.json","weights103.py","WEIGHT_PLAN103.md","TIMING_PLAN103.json")}
    files|={native103.BIN,a.OLD,ROOT/"Cargo.toml",ROOT/"Cargo.lock"}
    files.update(ROOT/s for s in read(D/"SOURCE_PATHS103.json")["paths"])
    for v in p["models"].values():files.add(Path(v["path"]))
    for x in list(sys.modules.values()):
        f=getattr(x,"__file__",None)
        if f:
            f=Path(f).resolve()
            if f.is_file() and ROOT in f.parents and f.suffix==".py":files.add(f)
    write(D/"NN_FREEZE103.json",dict(files={str(x):sha(x) for x in sorted(files)},planned_games=936,arms=list(a.ARMS),scope="Frozen before prospective games"))
def check():
    for p,h in read(D/"NN_FREEZE103.json")["files"].items():assert sha(p)==h,p
def game(s,j,seed,color,arm,ctx,m,model):
    h=j["opening"].copy();rows=[];before=s.ev.rows
    while old.outcome(h) is None:
        side=1-2*(len(h)%2);r=a.move(s,h,arm if side==color else "B32",seed,ctx,m,model)
        r["side"]=side;assert r["move"] not in h;rows.append(r);h=h+[r["move"]]
    assert s.ev.rows-before==sum(r["calls"] for r in rows)
    return dict(job=j,seed=seed,color=color,arm=arm,history=h,winner=old.outcome(h),rows=rows)
def worker(seed):
    check();p,m,model=inputs()
    path=RUN/f"NN103_{seed}.jsonl.gz";tmp=Path(str(path)+".partial");assert not path.exists() and not tmp.exists()
    ct=C.Counter()
    with native103.Native103(old.load_eval(seed)) as s,gzip.open(tmp,"wt",compresslevel=3) as out:
        ctx=old.nn_setup()
        for j in p["nn"]:
            turns=[("B32",1)]+[(arm,c) for arm in a.ARMS for c in j["color_order"]]
            random.Random(10300+seed*100+j["id"]).shuffle(turns)
            for arm,c in turns:
                g=game(s,j,seed,c,arm,ctx,m,model);out.write(json.dumps(g,separators=(",",":"),allow_nan=False)+"\n")
                ct.update(games=1,moves=len(g["rows"]),calls=sum(r["calls"] for r in g["rows"]))
            out.flush()
        assert s.ev.rows==s.checked==ct["calls"]
    tmp.rename(path)
    return dict(seed=seed,file=str(path),sha256=sha(path),counts=dict(ct))
def run():
    check();launch=read(D/"ARENA_LAUNCH103.json");assert launch["nn_freeze"]==sha(D/"NN_FREEZE103.json")
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context("spawn")) as ex:files=list(ex.map(worker,(41,101,211)))
    ct=C.Counter()
    for f in files:ct.update(f["counts"])
    assert ct["games"]==936
    write(D/"NN_LOCK103.json",dict(files=files,counts=dict(ct),freeze=sha(D/"NN_FREEZE103.json")))
    print("NN103",dict(ct),flush=True)
def verify_anchor(row,seed,model,diag,ct):
    r=row["receipt"];h=row["history"];assert row["move"]==r["move"] and r["history"]==h and row["calls"]==r["actual_nn"]==r["physical_nn"] and row["visits"]==r["visits"]
    oracle.cache_audit(r,h,ct)
    z=r.get("anchor103");tr=r.get("readout101",{}).get("trace",[])
    diag.update(moves=1,calls=row["calls"])
    assert r["request101"]["anchor103"] and r["request101"]["geom89_seed"]==seed
    if not z:
        assert r["initial103"] is None and (tr and tr[-1]["move"]==row["move"] or not tr and row["calls"]==0)
        diag["bypass"]+=1;return
    ss=r["initial103"];assert ss["history"]==h and ss["k"]==0 and ss["physical"]==1 and not ss["paths"] and not ss["steps"]
    assert z["parent"]==tr[-1]["move"] and tr[-1]["k"]==0
    b,c=z["pair"];assert ss["pair"]==z["pair"] and b!=c and c not in h and b not in h
    bd={a:(l,u) for a,l,u in ss["bounds"]};p={a:v for a,n,w,v in ss["edges"]}
    eligible=[a for a in ss["safe"] if bd[a][0]<bd[a][1]]
    assert b in eligible and c==min((x for x in eligible if x!=b),key=lambda x:(-p[x],x))
    assert all(n==0 and w==0 for _,n,w,_ in ss["edges"])
    # independent direct full covariance contraction, not Fit.pred
    geom=dict(ss["geometry"]);x=np.asarray([1.,len(h)/49.,len(h)%2,int(seed==41),int(seed==211),math.log(max(p[c],1e-12)/max(p[b],1e-12)),*((geom[c][i]-geom[b][i])/4. for i in range(6))])
    mu=x@model.M;cov=(1+x@model.P@x)*model.S
    mode="DIFF" if row["arm"].endswith("DIFF") else "FULL";ids=[2] if mode=="DIFF" else [1,2]
    V=cov[np.ix_(ids,ids)];cv=cov[ids,0];s=math.sqrt(float(cv@np.linalg.solve(V,cv)));m=float(mu[0])
    G=max(0.,s*math.exp(-.5*(m/s)**2)/math.sqrt(2*math.pi)+m*.5*math.erfc(-m/s/math.sqrt(2))) if s else max(m,0.)
    buy=row["arm"].startswith("FIXED") or row["arm"].startswith("KG") and G>.02
    assert buy==z["bought"];post=m
    diag["eligible"]+=1;diag["buy"]+=buy
    if buy:
        vs=z["visits"];assert [v["action"] for v in vs]==[b,c] and r["visits"]==2
        assert r["prefix87"]["paths"]==[[b],[c]]
        assert row["calls"]==1+sum(v["physical"] for v in vs)<=3
        for v in vs:
            assert v["path"]==[v["action"]] and v["before"]==[0,0.] and v["after"]==[1,v["root_return"]]
            assert -1<=v["root_return"]<=1 and v["logical"]==int(not v["terminal"])
            assert 0<=v["physical"]<=v["logical"]
            assert bool(v["terminal"])==(oracle.replay(h+v["path"],7,4)[2] is not None)
        y0,y1=[v["root_return"] for v in vs];O=np.array([(y0+y1)/math.sqrt(2),(y1-y0)/math.sqrt(2)])
        post=float(m+cv@np.linalg.solve(V,O[np.array(ids)-1]-mu[ids]))
        want=c if post>0 else b
        diag["posterior_switches"]+=want==c;diag["extra_calls"]+=row["calls"]-1
    else:
        assert row["calls"]==1 and r["visits"]==0 and z["visits"]==[]
        want=c if row["arm"]=="ANCH_PRIOR" and m>0 else b
        diag["prior_switches"]+=want==c
    assert want==row["move"]==z["chosen"]
    q=r["model103"][0];assert math.isclose(q["gain"],G,rel_tol=5e-12,abs_tol=5e-13)
    if buy:assert math.isclose(r["model103"][-1]["posterior"],post,rel_tol=5e-12,abs_tol=5e-13)
def audit():
    check();p,m,model=inputs();lock=read(D/"NN_LOCK103.json");assert lock["freeze"]==sha(D/"NN_FREEZE103.json")
    jobs={j["id"]:j for j in p["nn"]};idx={};diag=C.defaultdict(C.Counter);ct=C.Counter();aud=legacy.Auditor()
    for f in lock["files"]:
        assert sha(f["file"])==f["sha256"];local=C.Counter()
        with gzip.open(f["file"],"rt") as src:
            for l in src:
                g=json.loads(l);j=g["job"];seed=g["seed"];arm=g["arm"];color=g["color"];key=j["id"],seed,arm,color
                assert j==jobs[j["id"]] and key not in idx and seed==f["seed"]
                h=j["opening"].copy();board,hh,w=oracle.replay(h,7,4)
                for row in g["rows"]:
                    assert w is None and row["history"]==hh
                    side=1-2*(len(hh)%2);assert row["side"]==side and row["arm"]==(arm if side==color else "B32")
                    if row["arm"] in ("B32","PAID_PRIOR"):aud.nn(row,seed)
                    else:verify_anchor(row,seed,model,diag[row["arm"]],ct)
                    w=oracle.play_one(board,hh,row["move"],7,4)
                assert w==g["winner"] and w is not None and hh==g["history"]
                idx[key]={c:oracle.measure(g,c,.01) for c in ((1,-1) if arm=="B32" else (color,))}
                local.update(games=1,moves=len(g["rows"]),calls=sum(r["calls"] for r in g["rows"]))
        assert dict(local)==f["counts"]
    expected={(j["id"],seed,arm,c) for j in p["nn"] for seed in (41,101,211) for arm in ("B32",*a.ARMS) for c in ((1,) if arm=="B32" else (1,-1))}
    assert set(idx)==expected and len(idx)==936
    def summary(primary):
        js=[j for j in p["nn"] if j["primary"]==primary];rng=random.Random(2026120110371+int(not primary))
        draws=np.array([[rng.expovariate(1) for _ in js] for _ in range(8192)]);draws/=draws.sum(axis=1,keepdims=True)
        arms={};fam={}
        for arm in ("B32",*a.ARMS):
            ff=[];seats=[]
            for j in js:
                cc=[idx[j["id"],seed,arm,1 if arm=="B32" else c][c] for seed in (41,101,211) for c in (-1,1)]
                seats+=cc;ff.append(dict(job_id=j["id"],family=j["family"],**oracle.means(cc)))
            fam[arm]=ff;arms[arm]=oracle.arm_summary(ff,seats,draws,len(js)*3*(1 if arm=="B32" else 2))
        contrasts={}
        for arm in a.ARMS:
            for ref in ("B32","PAID_PRIOR","ANCH_PRIOR","FIXED_DIFF","FIXED_FULL"):
                if arm!=ref:contrasts[arm+"-"+ref]=oracle.contrast(fam[arm],fam[ref],draws,arm,ref)
        return dict(arms=arms,contrasts=contrasts,families=len(js))
    out=dict(physical_totals=lock["counts"],primary=summary(True),proof=summary(False),diagnostics={k:dict(v) for k,v in diag.items()},cache_audit=dict(ct),legacy_audit=dict(aud.ct),scope="Family-level, independent raw replay and direct Gaussian contraction; no native reviewer.")
    write(D/"NN_ANALYSIS103.json",out)
    print("NN_AUDIT103",out["physical_totals"],out["diagnostics"],flush=True)
def timing():
    check();p,m,model=inputs();ctx=old.nn_setup();rows=[]
    pool=read(D/"CAL_PLAN103.json")["jobs"]
    for seed in (41,101,211):
        with native103.Native103(old.load_eval(seed)) as s:
            hs=[j for j in pool if j["seed"]==seed][:8]
            for i,j in enumerate(hs):
                h=j["history"]
                if old.outcome(h) is not None:continue
                for rep in (-1,0,1,2):
                    arms=list(a.ARMS)+["B32"];random.Random(103000+seed*100+i*10+rep).shuffle(arms)
                    for arm in arms:
                        r=a.move(s,h,arm,seed,ctx,m,model)
                        rows.append(dict(seed=seed,family=j["family"],history=h,arm=arm,rep=rep,move=r["move"],calls=r["calls"],cpu_ns=r["cpu_ns"],wall_ns=r["wall_ns"]))
    # Assert deterministic repeated recommendations/calls.
    groups=C.defaultdict(set)
    for r in rows:groups[r["seed"],tuple(r["history"]),r["arm"]].add((r["move"],r["calls"]))
    assert all(len(x)==1 for x in groups.values())
    write(RUN/"TIMING103_RAW.json",rows)
    out={}
    for arm in ("B32",*a.ARMS):
        rr=[x for x in rows if x["arm"]==arm and x["rep"]>=0]
        out[arm]={k:sum(x[k] for x in rr)/len(rr) for k in ("calls","cpu_ns","wall_ns")}
    write(D/"TIMING103.json",dict(queries=len(rows),measured=sum(x["rep"]>=0 for x in rows),raw_sha=sha(RUN/"TIMING103_RAW.json"),means=out,scope="Fixed historical roots, repeated measurements not new strength evidence; within-host CPU/wall."))
    print("TIMING103",out,flush=True)
if __name__=="__main__":
    {"smoke":smoke,"freeze":freeze,"run":run,"audit":audit,"timing":timing}[sys.argv[1]]()
