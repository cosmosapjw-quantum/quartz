"""Same-evaluator fresh FULL versus SEQ, lane-specific retention frozen before outcomes."""
from paths106 import *
import collections as C,statistics as st,random,gzip,copy
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
GENERIC=("chess","go5","go9","hex_rollout","hex_mohex","hex7_rollout","hex7_mohex")
ARMS=("IFULL50","SEQ50")
def plans_generic():
    import multi103 as m
    oldplan=P103/"MULTIPLAN103.json";source=m.plan_sources
    m.PLAN=RUN/"CANDIDATE_MULTIPLAN106.json";m.FREEZE=RUN/"NOT_CREATED106.json"
    m.plan_sources=lambda:[*source(),oldplan]
    m.make_plan();p=read(m.PLAN);hist=read(P103/"MULTIAUDIT103.json")
    for lane,z in p["lanes"].items():
        lo,hi=hist["lanes"][lane]["contrasts"]["H50-D100"]["mean_utility_delta_bounds"]
        # Predeclared later roots to bound Go9 runtime; other lanes balance strata.
        ix=(5,7) if lane=="go9" else (2,6)
        jobs=[dict(z["jobs"][i],id=k,delta=.5 if lo>0 else 1.) for k,i in enumerate(ix)]
        z.update(jobs=jobs,game_ids=[0,1],shards=[[0],[1]])
    p.update(planned_games=70,arms=list(ARMS),shard_count=14,scope="Two fresh families per lane; inherited frozen evaluator/rules; lane retention chosen from Origin103 lower utility bound. Go9 later strata. FULL/SEQ identical delta.")
    for lane,z in p["lanes"].items():
        assert len(z["jobs"])==2 and len({j["family"] for j in z["jobs"]})==2
    write(D/"MULTIPLAN106.json",p)
    print("MULTIPLAN106",[(l,[j["delta"] for j in p["lanes"][l]["jobs"]]) for l in GENERIC],flush=True)
def plans_rapfi():
    import rapfi103 as r
    p=read(P103/"RAPFIPLAN103.json");e=r.E
    fs=set(p["prior_keys"])|{j["family"] for j in p["jobs"]}
    hist=read(P103/"RAPFIAUDIT103.json");val=hist["contrasts"]["H50-D100"]["utility"]["mean"]
    rng=random.Random(2026120110603);jobs=[]
    for i in range(2):
        while True:
            x,y=rng.randrange(4,11),rng.randrange(4,11)
            h=rng.sample([15*k+c for k in range(x-2,x+3) for c in range(y-2,y+3)],6)
            f=e.family(h)
            if f not in fs and e.replay(h,"freestyle")[2] is None:break
        fs.add(f);jobs.append(dict(id=i,opening=h,family=f,seed=rng.randrange(2**63),color_order=rng.sample([-1,1],2),split="ARENA",delta=.5 if val>0 else 1.))
    out=dict(jobs=jobs,assets=p["assets"],bridge=p["bridge"],bridge_sha256=p["bridge_sha256"],planned_games=10,price=.002,source=sha(P103/"RAPFIPLAN103.json"),retention_signal=val,scope="Same Rapfi evaluator, FULL vs SEQ at selected delta, both vs B128")
    for a in out["assets"]:assert sha(a["path"])==a["sha256"]
    assert sha(out["bridge"])==out["bridge_sha256"]
    write(D/"RAPFIPLAN106.json",out);print("RAPFIPLAN106",val,jobs,flush=True)
def check():
    for p,h in read(D/"ARENA_FREEZE106.json")["files"].items():assert sha(p)==h,p
def generic_setup():
    import multi103 as m
    m.PLAN=D/"MULTIPLAN106.json"
    orig=m.request
    def request(h,j,a,audit=False):
        q=orig(h,j,a,audit)
        if a in ARMS:q["resident100"]["delta"]=j["delta"]
        return q
    m.request=request
    return m
def generic_worker(key):
    check();lane,i=key;m=generic_setup();p=read(m.PLAN);j=p["lanes"][lane]["jobs"][i];horizon=p["lanes"][lane]["horizon"]
    scratch=RUN/"external"/f"{lane}_{i}";scratch.mkdir(parents=True,exist_ok=True);os.chdir(scratch)
    path=RUN/"external"/f"{lane}_{i}.jsonl.gz";tmp=Path(str(path)+".partial");assert not path.exists() and not tmp.exists()
    ct=C.Counter()
    with m.Quartz(lane) as q,gzip.open(tmp,"wt",compresslevel=3) as f:
        first=m.br.replay(q.g,j["h"],j["fen"]).current_player()
        turns=[("B32",first)]+[(a,c) for a in ARMS for c in (first,1-first)]
        random.Random(j["seed"]+106).shuffle(turns)
        for arm,c in turns:
            g=m.play(q,j,arm,c,horizon)
            f.write(json.dumps(g,separators=(",",":"),allow_nan=False)+"\n");f.flush()
            ct.update(games=1,moves=len(g["rows"]),calls=sum(x["receipt"]["calls"] for x in g["rows"]),terminal=int(g["terminal"]),censored=int(not g["terminal"]))
    tmp.rename(path);print("GENERIC106",lane,i,dict(ct),flush=True);return dict(lane=lane,id=i,file=str(path),sha256=sha(path),counts=dict(ct))
def rapfi_worker(i):
    check();import rapfi103 as r
    p=read(D/"RAPFIPLAN106.json");j=p["jobs"][i];r.WORK=RUN/"rapfi"/str(i);r.WORK.mkdir(parents=True,exist_ok=True)
    path=RUN/"rapfi"/f"RAPFI106_{i}.jsonl.gz";tmp=Path(str(path)+".partial");assert not path.exists() and not tmp.exists()
    ct=C.Counter()
    with r.Server() as s,gzip.open(tmp,"wt",compresslevel=3) as f:
        turns=[("B128",1)]+[(a,c) for a in ARMS for c in j["color_order"]]
        random.Random(j["seed"]+106).shuffle(turns)
        for arm,c in turns:
            h=j["opening"].copy();rows=[]
            while True:
                _,side,w=r.E.replay(h,"freestyle")
                if w is not None:break
                a=arm if side==c else "B128";z=r.move(s,h,j,a,delta=j["delta"] if a!="B128" else None);rows.append(z);h.append(z["move"])
            g=dict(job=j,arm=arm,color=c,winner=w,history=h,rows=rows)
            f.write(json.dumps(g,separators=(",",":"),allow_nan=False)+"\n");f.flush()
            ct.update(games=1,moves=len(rows),calls=sum(x["calls"] for x in rows),terminal=1,censored=0)
    tmp.rename(path);print("RAPFI106",i,dict(ct),flush=True);return dict(lane="rapfi",id=i,file=str(path),sha256=sha(path),counts=dict(ct))
def run_generic():
    check();jobs=[(l,i) for l in ("go9","go5","chess","hex7_mohex","hex7_rollout","hex_mohex","hex_rollout") for i in range(2)]
    files=[];errors={}
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context("spawn")) as ex:
        futures={ex.submit(generic_worker,j):j for j in jobs}
        for f in as_completed(futures):
            try:files.append(f.result())
            except Exception as e:errors[str(futures[f])]=repr(e)
    write(D/"MULTILOCK106.json",dict(files=sorted(files,key=lambda z:(z["lane"],z["id"])),errors=errors,freeze=sha(D/"ARENA_FREEZE106.json")))
    print("GENERIC_DONE106",len(files),errors,flush=True)
def run_rapfi():
    check()
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context("spawn")) as ex:files=list(ex.map(rapfi_worker,range(2)))
    write(D/"RAPFILOCK106.json",dict(files=files,freeze=sha(D/"ARENA_FREEZE106.json")))
def summarize(lane,files,price):
    data={};counts=C.Counter()
    if lane=="rapfi":
        import rapfi103 as r
        plan=read(D/"RAPFIPLAN106.json")
    else:
        m=generic_setup();plan=read(D/"MULTIPLAN106.json");gp=m.br.pyspiel.load_game(plan["games"][m.gamekey(lane)])
    for f in files:
        assert sha(f["file"])==f["sha256"];local=C.Counter()
        for g in map(json.loads,gzip.open(f["file"],"rt")):
            j=g["job"];a=g["arm"];c=g["color"];k=j["id"],a,c
            assert k not in data
            if lane=="rapfi":
                assert j==plan["jobs"][j["id"]];h=j["opening"].copy()
                for v in g["rows"]:
                    _,side,w=r.E.replay(h,"freestyle");role=a if side==c else "B128"
                    assert w is None and v["history"]==h and v["side"]==side and v["arm"]==role
                    z=v["receipt"];q=v["request"]
                    if role=="B128":r.old.safe.verify(z,q)
                    else:
                        assert q["resident100"]["delta"]==j["delta"] and q["resident100"]["completion102"]==("early" if role=="SEQ50" else "full")
                        r.verify.verify_rap(z,q)
                    assert v["calls"]==z.get("physical_nn",z["NN_calls"]) and v["move"]==z["best"];h.append(v["move"])
                _,_,w=r.E.replay(h,"freestyle");assert h==g["history"] and w is not None and w==g["winner"]
                term=True;Y=c*w
                own=[v for v in g["rows"] if v["side"]==c];calls=sum(v["calls"] for v in own);cpu=sum(v["cpu_ns"] for v in own);allcalls=sum(v["calls"] for v in g["rows"])
            else:
                assert j==plan["lanes"][lane]["jobs"][j["id"]];h=j["h"].copy();s=m.br.replay(gp,h,j["fen"])
                for v in g["rows"]:
                    role=a if s.current_player()==c else "B32";assert v["h"]==h and v["player"]==s.current_player() and v["arm"]==role
                    z=v["receipt"];m.inspect(gp,h,j,z,role);h.append(z["move"]);s.apply_action(z["move"])
                term,censor=m.terminal_status(lane,s,h,len(g["rows"]),plan["lanes"][lane]["horizon"])
                assert h==g["history"] and term==g["terminal"] and censor==g["censor"] and g["returns"]==(s.returns() if term else None)
                Y=g["returns"][c] if term else None
                own=[v["receipt"] for v in g["rows"] if v["player"]==c];calls=sum(v["calls"] for v in own);cpu=sum(v["python_cpu_ns"]+v["rust_cpu_ns"]+v["external_cpu_ns"] for v in own);allcalls=sum(v["receipt"]["calls"] for v in g["rows"])
            data[k]=dict(history=h,terminal=term,Y=Y,calls=calls,cpu=cpu,allcalls=allcalls,rows=g["rows"])
            local.update(games=1,moves=len(g["rows"]),calls=allcalls,terminal=int(term),censored=int(not term))
        assert dict(local)==f["counts"];counts.update(local)
    pairs=[];arms={}
    for a in ARMS:
        rr=[v for k,v in data.items() if k[1]==a];n=len(rr)
        if not n:continue
        ys=[v["Y"] for v in rr if v["terminal"]];missing=n-len(ys)
        arms[a]=dict(games=n,terminal=len(ys),W=sum(y==1 for y in ys),D=sum(y==0 for y in ys),L=sum(y==-1 for y in ys),score_bounds=[(sum(ys)+len(ys))/(2*n),(sum(ys)+len(ys)+2*missing)/(2*n)],calls_game=st.mean(v["calls"] for v in rr),cpu_ms_game=st.mean(v["cpu"] for v in rr)/1e6)
    for k,v in data.items():
        if k[1]!="IFULL50":continue
        z=data[k[0],"SEQ50",k[2]]
        equal=v["history"]==z["history"] and (v["terminal"],v["Y"])==(z["terminal"],z["Y"])
        if equal:
            # Common trajectory implies same latent continuation, but observed censored payoff unknown.
            assert z["calls"]<=v["calls"] and z["allcalls"]<=v["allcalls"]
            bounds=[0.,0.] if v["terminal"] else [-2.,2.]
        else:bounds=[z["Y"]-v["Y"]]*2 if z["terminal"] and v["terminal"] else [-2.,2.]
        ds=v["calls"]-z["calls"];pairs.append(dict(family=k[0],color=k[2],equal=equal,terminal=v["terminal"] and z["terminal"],saved=ds,cpu_delta_ms=(z["cpu"]-v["cpu"])/1e6,utility_bounds=[x+price*ds for x in bounds]))
    return dict(counts=dict(counts),arms=arms,pairs=pairs,role_pairs=len(pairs),equal_history=sum(x["equal"] for x in pairs),saved_calls=sum(x["saved"] for x in pairs),mean_utility_bounds=[st.mean(x["utility_bounds"][i] for x in pairs) if pairs else None for i in (0,1)])
def audit_generic():
    l=read(D/"MULTILOCK106.json");assert l["freeze"]==sha(D/"ARENA_FREEZE106.json")
    out={lane:summarize(lane,[f for f in l["files"] if f["lane"]==lane],.01) for lane in GENERIC}
    write(D/"MULTIAUDIT106.json",dict(lanes=out,errors=l["errors"],scope="Same-evaluator paired mini-arena; no pooled cross-game inference; censored outcomes bounded."))
    print("MULTIAUDIT106",[(l,v["counts"],v["equal_history"],v["saved_calls"]) for l,v in out.items()],flush=True)
def audit_rapfi():
    l=read(D/"RAPFILOCK106.json");z=summarize("rapfi",l["files"],.002);write(D/"RAPFIAUDIT106.json",z);print("RAPFIAUDIT106",z["counts"],z["arms"],z["saved_calls"],flush=True)
if __name__=="__main__":{"plan_generic":plans_generic,"plan_rapfi":plans_rapfi,"run_generic":run_generic,"run_rapfi":run_rapfi,"audit_generic":audit_generic,"audit_rapfi":audit_rapfi}[sys.argv[1]]()
