"""Bounded external budget controller: generic 16/24 + certificate; Rapfi64 mask comparator."""
from paths107 import *
import collections as C,statistics as st,random,gzip,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
GENERIC=("chess","go5","go9","hex_rollout","hex_mohex","hex7_rollout","hex7_mohex")
ARMS=("IFULL50","SEQ50")
GENBIN=RUN/"quartz_multigame107"
def generic_plan():
    import multi103 as m
    old=m.plan_sources
    m.PLAN=RUN/"CANDIDATE_MULTIPLAN107.json";m.FREEZE=RUN/"NOT_CREATED107.json"
    prior=ROOT.parent/"quartz_origin106_hurdle_run_20261201/CANDIDATE_MULTIPLAN106.json"
    m.plan_sources=lambda:[*old(),P103/"MULTIPLAN103.json",P106/"MULTIPLAN106.json",prior]
    m.make_plan();p=read(m.PLAN);last=read(P106/"MULTIPLAN106.json")
    for lane,z in p["lanes"].items():
        ix=(5,7) if lane=="go9" else (2,6)
        jobs=[dict(z["jobs"][i],id=k,lane=lane,delta=last["lanes"][lane]["jobs"][0]["delta"]) for k,i in enumerate(ix)]
        z.update(jobs=jobs,game_ids=[0,1],shards=[[0],[1]])
    p.update(planned_games=70,arms=list(ARMS),shard_count=14,scope="New two families per lane, prior retention fixed, same low cap 16 if legal<=16 else24; baseline32 unchanged.")
    for lane,z in p["lanes"].items():
        assert len({j["family"] for j in z["jobs"]})==2
        assert not {j["family"] for j in z["jobs"]}&{j["family"] for j in last["lanes"][lane]["jobs"]}
    write(D/"MULTIPLAN107.json",p);print("GENPLAN107",len(p["lanes"]),flush=True)
def rapfi_plan():
    import rapfi103 as r
    p=read(P103/"RAPFIPLAN103.json");e=r.E;last=read(P106/"RAPFIPLAN106.json")
    fs=set(p["prior_keys"])|{j["family"] for j in p["jobs"]}|{j["family"] for j in last["jobs"]}
    rng=random.Random(2026120110703);jobs=[]
    for i in range(2):
        while True:
            x,y=rng.randrange(4,11),rng.randrange(4,11);h=rng.sample([15*k+c for k in range(x-2,x+3) for c in range(y-2,y+3)],6);f=e.family(h)
            if f not in fs and e.replay(h,"freestyle")[2] is None:break
        fs.add(f);jobs.append(dict(id=i,opening=h,family=f,seed=rng.randrange(2**63),color_order=rng.sample([-1,1],2),split="ARENA",delta=last["jobs"][0]["delta"]))
    out=dict(jobs=jobs,assets=p["assets"],bridge=p["bridge"],bridge_sha256=p["bridge_sha256"],planned_games=10,price=.002,source=sha(P106/"RAPFIPLAN106.json"),scope="Same Rapfi cap64/retention; SEQ64 versus mask-zero SKIP64, both vs B128; no new native Rapfi cap.")
    for a in out["assets"]:assert sha(a["path"])==a["sha256"]
    assert sha(out["bridge"])==out["bridge_sha256"];write(D/"RAPFIPLAN107.json",out);print("RAPPLAN107",len(jobs),flush=True)
def setup():
    import multi103 as m
    m.PLAN=D/"MULTIPLAN107.json";p=read(m.PLAN)
    if getattr(m,"configured107",False):return m
    orig=m.request;inspect=m.inspect
    games={l:m.br.pyspiel.load_game(p["games"][m.gamekey(l)]) for l in GENERIC}
    def request(h,j,a,audit=False):
        q=orig(h,j,a,audit)
        if a in ARMS:
            n=len(m.br.replay(games[j["lane"]],h,j["fen"]).legal_actions())
            q.update(cap=16 if n<=16 else 24,cap107=True)
            q["resident100"]["delta"]=j["delta"]
        return q
    def inspect107(game,h,j,r,a,audit=False):
        inspect(game,h,j,r,a,audit)
        q=request(h,j,a,audit)
        assert r["visits"]<=q["cap"] and r["calls"]<=q["cap"]+(5 if a in ARMS else 1)
        if r.get("root") is not None:assert r["root"]["evaluator_calls"]<=q["cap"]+1
    m.request=request;m.inspect=inspect107;m.configured107=True
    return m
def rapmove(s,h,j,a,audit=False):
    import rapfi103 as r
    if a=="B128":return r.move(s,h,j,a,audit=audit)
    assert a in ("SEQ64","SKIP64")
    q=dict(cmd="research_rapfi_k48",history=h.copy(),seed=r.E.seed(j,len(h)),cap=64,horizons=None,lock=True,trace=False,budget88=True,resident100=dict(delta=j["delta"],guard=True,audit=audit,mask=15 if a=="SEQ64" else 0,guard_delta=1.,completion102="early"))
    t=time.perf_counter_ns();c=time.process_time_ns();v=s.request(q);cpu=time.process_time_ns()-c;wall=time.perf_counter_ns()-t
    assert "error" not in v,v
    r.verify.verify_rap(v,q)
    z=v.get("resident100")
    if a=="SKIP64" and z:assert z.get("inactive") and z["extra"]==0
    return dict(move=v["best"],calls=v.get("physical_nn",v["NN_calls"]),visits=v["visits"],side=1-2*(len(h)%2),history=h.copy(),route=v["cause"],cpu_ns=cpu+sum(v["cpu_ns"]),python_cpu_ns=cpu,rust_cpu_ns=v["cpu_ns"][0],external_cpu_ns=v["cpu_ns"][1],wall_ns=wall,receipt=v,request=q,arm=a)
def smoke_generic():
    m=setup();p=read(D/"MULTIPLAN107.json");last=read(P106/"MULTIPLAN106.json");out={}
    for lane in GENERIC:
        j=dict(last["lanes"][lane]["jobs"][0],lane=lane);scratch=RUN/"smoke"/lane;scratch.mkdir(parents=True,exist_ok=True);os.chdir(scratch)
        with m.Quartz(lane,binary=GENBIN) as q,m.Quartz(lane,binary=m.NEW,tag="old") as old:
            b=old.query(j["h"],j,"B32");a=q.query(j["h"],j,"B32")
            assert m.semantic(a)==m.semantic(b)
            f=q.query(j["h"],j,"IFULL50",audit=True);s=q.query(j["h"],j,"SEQ50",audit=True)
            m.verification.compare(f,s,"move","calls")
            out[lane]=dict(cap=m.request(j["h"],j,"SEQ50")["cap"],baseline=b["calls"],full=f["calls"],early=s["calls"],same_move=f["move"]==s["move"],baseline_parity=True)
    write(D/"GENERIC_SMOKE107.json",out);print("GENERIC_SMOKE107",out,flush=True)
def smoke_rapfi():
    import rapfi103 as r
    j=read(P106/"RAPFIPLAN106.json")["jobs"][0];r.WORK=RUN/"smoke"/"rapfi";r.WORK.mkdir(parents=True,exist_ok=True)
    with r.Server() as s:
        z={a:rapmove(s,j["opening"],j,a,audit=True) for a in ("B128","SEQ64","SKIP64")}
    write(D/"RAPFI_SMOKE107.json",{a:dict(calls=v["calls"],move=v["move"],request=v["request"],receipt=v["receipt"]) for a,v in z.items()})
    print("RAPFI_SMOKE107",[(a,v["calls"],v["move"]) for a,v in z.items()],flush=True)
def check():
    for p,h in read(D/"ARENA_FREEZE107.json")["files"].items():assert sha(p)==h,p
def generic_worker(key):
    check();lane,i=key;m=setup();p=read(D/"MULTIPLAN107.json");j=p["lanes"][lane]["jobs"][i];horizon=p["lanes"][lane]["horizon"]
    scratch=RUN/"external"/f"{lane}_{i}";scratch.mkdir(parents=True,exist_ok=True);os.chdir(scratch)
    path=RUN/"external"/f"{lane}_{i}.jsonl.gz";tmp=Path(str(path)+".partial");assert not path.exists() and not tmp.exists();ct=C.Counter()
    with m.Quartz(lane,binary=GENBIN) as q,gzip.open(tmp,"wt",compresslevel=3) as f:
        first=m.br.replay(q.g,j["h"],j["fen"]).current_player()
        turns=[("B32",first)]+[(a,c) for a in ARMS for c in (first,1-first)]
        random.Random(j["seed"]+107).shuffle(turns)
        for arm,c in turns:
            g=m.play(q,j,arm,c,horizon)
            f.write(json.dumps(g,separators=(",",":"),allow_nan=False)+"\n");f.flush()
            ct.update(games=1,moves=len(g["rows"]),calls=sum(x["receipt"]["calls"] for x in g["rows"]),terminal=int(g["terminal"]),censored=int(not g["terminal"]))
    tmp.rename(path);print("GEN107",lane,i,dict(ct),flush=True);return dict(lane=lane,id=i,file=str(path),sha256=sha(path),counts=dict(ct))
def rapfi_worker(i):
    check();import rapfi103 as r
    p=read(D/"RAPFIPLAN107.json");j=p["jobs"][i];r.WORK=RUN/"rapfi"/str(i);r.WORK.mkdir(parents=True,exist_ok=True)
    path=RUN/"rapfi"/f"RAPFI107_{i}.jsonl.gz";tmp=Path(str(path)+".partial");assert not path.exists() and not tmp.exists();ct=C.Counter()
    with r.Server() as s,gzip.open(tmp,"wt",compresslevel=3) as f:
        turns=[("B128",1)]+[(a,c) for a in ("SEQ64","SKIP64") for c in j["color_order"]]
        random.Random(j["seed"]+107).shuffle(turns)
        for arm,c in turns:
            h=j["opening"].copy();rows=[]
            while True:
                _,side,w=r.E.replay(h,"freestyle")
                if w is not None:break
                v=rapmove(s,h,j,arm if side==c else "B128");rows.append(v);h.append(v["move"])
            g=dict(job=j,arm=arm,color=c,winner=w,history=h,rows=rows);f.write(json.dumps(g,separators=(",",":"),allow_nan=False)+"\n");f.flush()
            ct.update(games=1,moves=len(rows),calls=sum(x["calls"] for x in rows),terminal=1,censored=0)
    tmp.rename(path);print("RAP107",i,dict(ct),flush=True);return dict(lane="rapfi",id=i,file=str(path),sha256=sha(path),counts=dict(ct))
def run(kind):
    check()
    tasks=[(l,i) for l in ("go9","go5","chess","hex7_mohex","hex7_rollout","hex_mohex","hex_rollout") for i in range(2)] if kind=="generic" else list(range(2))
    fn=generic_worker if kind=="generic" else rapfi_worker;files=[];errors={}
    with ProcessPoolExecutor(max_workers=4 if kind=="generic" else 2,mp_context=mp.get_context("spawn")) as ex:
        futures={ex.submit(fn,j):j for j in tasks}
        for f in as_completed(futures):
            try:files.append(f.result())
            except Exception as e:errors[str(futures[f])]=repr(e)
    write(D/("MULTILOCK107.json" if kind=="generic" else "RAPFILOCK107.json"),dict(files=sorted(files,key=lambda z:(z["lane"],z["id"])),errors=errors,freeze=sha(D/"ARENA_FREEZE107.json")))
    print("DONE107",kind,len(files),errors,flush=True)
    if errors:raise RuntimeError(errors)
def summarize(lane,files,price):
    data={};counts=C.Counter();israp=lane=="rapfi";cap_counts=C.Counter()
    if israp:
        import rapfi103 as r
        plan=read(D/"RAPFIPLAN107.json");arms=("SEQ64","SKIP64");base="B128"
    else:
        m=setup();plan=read(D/"MULTIPLAN107.json");gp=m.br.pyspiel.load_game(plan["games"][m.gamekey(lane)]);arms=ARMS;base="B32"
    for f in files:
        assert sha(f["file"])==f["sha256"];local=C.Counter()
        for g in map(json.loads,gzip.open(f["file"],"rt")):
            j=g["job"];a=g["arm"];c=g["color"];k=j["id"],a,c;assert k not in data
            if israp:
                assert j==plan["jobs"][j["id"]];h=j["opening"].copy()
                for v in g["rows"]:
                    _,side,w=r.E.replay(h,"freestyle");role=a if side==c else base
                    assert w is None and v["history"]==h and v["side"]==side and v["arm"]==role
                    z=v["receipt"];q=v["request"]
                    if role==base:r.old.safe.verify(z,q)
                    else:
                        assert q["resident100"]["delta"]==j["delta"] and q["resident100"]["mask"]==(15 if role=="SEQ64" else 0)
                        r.verify.verify_rap(z,q)
                    assert v["calls"]==z.get("physical_nn",z["NN_calls"]) and v["move"]==z["best"];h.append(v["move"])
                _,_,w=r.E.replay(h,"freestyle");assert h==g["history"] and w is not None and w==g["winner"];term=True;Y=c*w
                own=[v for v in g["rows"] if v["side"]==c];allcalls=sum(v["calls"] for v in g["rows"]);calls=sum(v["calls"] for v in own);cpu=sum(v["cpu_ns"] for v in own)
            else:
                assert j==plan["lanes"][lane]["jobs"][j["id"]];h=j["h"].copy();s=m.br.replay(gp,h,j["fen"])
                for v in g["rows"]:
                    role=a if s.current_player()==c else base;assert v["h"]==h and v["player"]==s.current_player() and v["arm"]==role
                    z=v["receipt"];m.inspect(gp,h,j,z,role)
                    if role in ARMS:cap_counts[str(m.request(h,j,role)["cap"])]+=1
                    h.append(z["move"]);s.apply_action(z["move"])
                term,censor=m.terminal_status(lane,s,h,len(g["rows"]),plan["lanes"][lane]["horizon"])
                assert h==g["history"] and term==g["terminal"] and censor==g["censor"] and g["returns"]==(s.returns() if term else None)
                Y=g["returns"][c] if term else None
                own=[v["receipt"] for v in g["rows"] if v["player"]==c];calls=sum(v["calls"] for v in own);cpu=sum(v["python_cpu_ns"]+v["rust_cpu_ns"]+v["external_cpu_ns"] for v in own);allcalls=sum(v["receipt"]["calls"] for v in g["rows"])
            data[k]=dict(history=h,terminal=term,Y=Y,calls=calls,cpu=cpu,allcalls=allcalls,rows=g["rows"])
            local.update(games=1,moves=len(g["rows"]),calls=allcalls,terminal=int(term),censored=int(not term))
        assert dict(local)==f["counts"];counts.update(local)
    assert len(data)==10
    summary={};pairs=[];family={}
    for a in arms:
        rr=[v for k,v in data.items() if k[1]==a];ys=[v["Y"] for v in rr if v["terminal"]];n=len(rr);missing=n-len(ys)
        summary[a]=dict(games=n,terminal=len(ys),W=sum(y==1 for y in ys),D=sum(y==0 for y in ys),L=sum(y==-1 for y in ys),score_bounds=[(sum(ys)+len(ys))/(2*n),(sum(ys)+len(ys)+2*missing)/(2*n)],calls_game=st.mean(v["calls"] for v in rr),cpu_ms_game=st.mean(v["cpu"] for v in rr)/1e6)
        rows=[]
        for i in range(2):
            rr=[v for k,v in data.items() if k[0]==i and k[1]==a];mir=next(v for k,v in data.items() if k[0]==i and k[1]==base)
            assert len(rr)==2
            # Mirror both roles yields exactly zero signed payoff if terminal, total calls/2.
            lo=sum(v["Y"] if v["terminal"] else -1. for v in rr)/2
            hi=sum(v["Y"] if v["terminal"] else 1. for v in rr)/2
            dc=st.mean(v["calls"] for v in rr)-mir["allcalls"]/2
            rows.append(dict(family=i,net_bounds=[lo-price*dc,hi-price*dc],payoff_bounds=[lo,hi],calls_delta=dc))
        family[a]=rows
    for k,v in data.items():
        if k[1]!=arms[0]:continue
        z=data[k[0],arms[1],k[2]];eq=v["history"]==z["history"] and (v["terminal"],v["Y"])==(z["terminal"],z["Y"])
        if not israp:
            assert eq and z["calls"]<=v["calls"]
            for x,y in zip(v["rows"],z["rows"]):
                if x["arm"]=="IFULL50":m.verification.compare(x["receipt"],y["receipt"],"move","calls")
        bounds=[z["Y"]-v["Y"]]*2 if z["terminal"] and v["terminal"] else [-2.,2.]
        ds=v["calls"]-z["calls"];pairs.append(dict(family=k[0],color=k[2],equal=eq,terminal=v["terminal"] and z["terminal"],saved=ds,cpu_delta_ms=(z["cpu"]-v["cpu"])/1e6,utility_bounds=[x+price*ds for x in bounds]))
    return dict(counts=dict(counts),arms=summary,vs_mirror=family,pairs=pairs,role_pairs=len(pairs),equal_history=sum(x["equal"] for x in pairs),saved_calls=sum(x["saved"] for x in pairs),mean_utility_bounds=[st.mean(x["utility_bounds"][i] for x in pairs) for i in (0,1)],cap_counts=dict(cap_counts))
def audit(kind):
    l=read(D/("MULTILOCK107.json" if kind=="generic" else "RAPFILOCK107.json"));assert not l["errors"] and l["freeze"]==sha(D/"ARENA_FREEZE107.json")
    z={lane:summarize(lane,[f for f in l["files"] if f["lane"]==lane],.002 if lane=="rapfi" else .01) for lane in (GENERIC if kind=="generic" else ("rapfi",))}
    write(D/("MULTIAUDIT107.json" if kind=="generic" else "RAPFIAUDIT107.json"),dict(lanes=z,scope="Same evaluator, exploratory two families per lane; generic lower cap FULL/SEQ equality, Rapfi different decision policy; actual cost and payoff intervals separate."))
    print("AUDIT107",[(k,v["counts"],v["equal_history"],v["saved_calls"],v["arms"],v["cap_counts"]) for k,v in z.items()],flush=True)
if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd in ("generic_plan","rapfi_plan","smoke_generic","smoke_rapfi"):globals()[cmd]()
    elif cmd.startswith("run_"):run(cmd[4:])
    elif cmd.startswith("audit_"):audit(cmd[6:])
    else:raise ValueError(cmd)
