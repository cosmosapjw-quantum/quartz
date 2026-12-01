from checkpoint110 import *
import random,gzip,collections as C,time
import sys,os
sys.path.insert(0,str(P109))
import experiment109 as prev
from seq_math110 import bellman,mean
LANE="hex7_mohex";NEW=RUN/"quartz_multigame110";OLD=ROOT.parent/"quartz_origin109_paid_run_20261201/quartz_multigame109"
prev.rt.RUN=RUN;prev.rt.BIN=NEW;prev.e108.rt=prev.rt
MODES=("SAFE","PAIR1","B1","R1","Q0","KG1","KG2","KG3")
ACTIVE=None
def get_pair(r):return prev.get_pair(r)
def full_cert(old,now,k,d):
    ints=[]
    for (n,w),(_,s),t in zip(old,now,k):
        lo=hi=s
        for _ in range(2-t):lo-=1.;hi+=1.
        def f(v):
            return max(-1.,min(1.,(v-w)/2 if d==0 else v/(n+2) if d==1 else (d*w+(v-w))/(d*n+2)))
        ints.append((f(lo),f(hi)))
    a,b=ints
    return 0 if a[0]>=b[1] else 1 if b[0]>a[1] else None
def state_model(old,now,k,d):
    return tuple((max(-den,min(den,d*w+(s-w))),den) for (n,w),(_,s),j in zip(old,now,k) for den in [(d*n if d*n>0 else 1.)+j])
def legacy(old):
    (n,w),(k,v)=old
    return (w-2)/(n+2)-(v+2)/(k+2)>1e-10
def audit(v,j,mode):
    root=v.get("root")
    if not root:
        assert v["route"] in ("WIN1","SOLE") and v["calls"]==0;return
    pair=get_pair(v)
    if pair is None:
        assert v["move"]==v["original"] and v["calls"]==root["evaluator_calls"];return
    b,r,old=pair;z=v.get("seq110")
    assert z is not None,"missing seq110 receipt"
    assert z["mode"]==mode and z["old"]==[list(x) for x in old]
    assert [z["incumbent"],z["rival"]]==[b,r]
    d=j["delta"];now=[list(x) for x in old];k=[0,0];total=0
    expected_reason=None;expected_move=None
    for t,step in enumerate(z["steps"]):
        assert step["before"]==now and step["arm"] in (0,1)
        i=step["arm"];assert k[i]<2
        if mode=="SAFE":
            assert full_cert(old,now,k,d) is None and i==t%2
        elif mode in ("B1","R1","PAIR1"):
            assert i==({"B1":[0],"R1":[1],"PAIR1":[0,1]}[mode][t])
        elif mode.startswith("KG"):
            q=state_model(old,now,k,d);_,choice=bellman(q,tuple(k),int(mode[-1])-t,.01)
            # near-exact ties allow only the documented epsilon discrepancy
            assert choice==i,(mode,t,choice,i,q)
        after=step["after"];assert after[1-i]==now[1-i] and after[i][0]==now[i][0]+1
        assert now[i][1]-1<=after[i][1]<=now[i][1]+1
        assert step["calls"] in (0,1);total+=step["calls"];now=after;k[i]+=1
    assert z["new"]==now and z["used"]==k and total==z["extra"]==v["calls"]-root["evaluator_calls"]
    assert z["root_n_after"]==root["root_n"]+sum(k)
    if legacy(old):assert not sum(k);expected_move=b;expected_reason="legacy_guard"
    elif mode=="SAFE":
        ci=full_cert(old,now,k,d);assert ci is not None
        expected_move=[b,r][ci];expected_reason="certificate"
    else:
        q=state_model(old,now,k,d);expected_move=[b,r][int(mean(*q[1])>mean(*q[0]))]
        if mode.startswith("KG"):
            _,choice=bellman(q,tuple(k),int(mode[-1])-sum(k),.01);assert choice is None
        else:assert sum(k)=={"B1":1,"R1":1,"PAIR1":2,"Q0":0}[mode]
        expected_reason="partial"
    assert z["reason"]==expected_reason and z["chosen"]==v["move"]==expected_move
def setup():
    m=prev.setup();m.PLAN=D/"PLAN110.json"
    if getattr(m,"seq110_ready",False):return m
    old=m.request;inspect=m.inspect
    def request(h,j,arm,audit=False):
        q=old(h,j,arm,audit)
        if ACTIVE is not None and arm=="SEQ50":q["seq110"]=ACTIVE
        return q
    def inspection(game,h,j,r,arm,audit_=False):
        if ACTIVE is None or arm!="SEQ50":return inspect(game,h,j,r,arm,audit_)
        s=m.br.replay(game,h,j["fen"]);assert r["move"] in s.legal_actions()
        if r["route"] in ("WIN1","SOLE"):return inspect(game,h,j,r,arm,audit_)
        audit(r,j,ACTIVE)
    m.request=request;m.inspect=inspection;m.seq110_ready=True
    return m
class Session(prev.Session):
    def __enter__(self):
        self.cwd=Path.cwd();os.chdir(self.work)
        self.m=setup();self.s=self.m.Quartz(self.lane,binary=self.binary)
        self.horizon=read(D/"PLAN110.json")["lanes"][LANE]["horizon"]
        self.s.__enter__();return self
    def move(self,h,j,arm,models=None,audit=False):
        global ACTIVE
        if arm=="WINNER":arm=models["mode"]
        if arm not in MODES:return super().move(h,j,arm,None,audit)
        assert ACTIVE is None
        side,term,censor,_=self.status(h,j);assert not(term or censor)
        t=time.perf_counter_ns();ACTIVE=arm
        try:
            v=self.s.query(h.copy(),j,"SEQ50",audit=audit);q=self.m.request(h.copy(),j,"SEQ50",audit);q["n"]=self.s.g.num_distinct_actions()
        finally:ACTIVE=None
        z=v.get("seq110",{})
        return dict(move=v["move"],calls=v["calls"],visits=v["visits"],side=side,history=h.copy(),arm=arm,chosen=z.get("reason","proof"),receipt=v,request=q,cpu_ns=sum(v[k] for k in ("python_cpu_ns","rust_cpu_ns","external_cpu_ns")),wall_ns=time.perf_counter_ns()-t,controller_cpu_ns=z.get("decision_ns",0))
def plan():
    m=prev.rt.setup_generic();old=read(P109/"PLAN109.json");game=m.br.pyspiel.load_game(old["games"]["hex7"])
    used=set();hashes={}
    for f in [*map(Path,old["exclusion_sources"]),P109/"PLAN109.json"]:
        if str(f) in old["exclusion_sources"]:assert sha(f)==old["exclusion_sources"][str(f)]
        x=read(f);hashes[str(f)]=sha(f)
        for ll in (LANE,"hex7_rollout"):
            for j in x.get("lanes",{}).get(ll,{}).get("jobs",[]):
                used.add(m.canonical("hex7",m.br.replay(game,j["h"],j.get("fen"))))
        used.update(x.get("canonical_exclusion",{}).get("hex7",{}).get("prior_canonical_keys",[]))
    prior=len(used);rng=random.Random(2026120111003);jobs=[]
    for i,L in enumerate([10,16,22,28,12,18,24,30,11,19,27,35]):
        while True:
            h=m.historical.random_history(game,rng,L,False);s=m.br.replay(game,h,None);fam=m.canonical("hex7",s)
            if not s.is_terminal() and fam not in used:break
        used.add(fam);jobs.append(dict(id=i,lane=LANE,h=h,fen=None,seed=rng.randrange(2**63),family=fam,split="DEV" if i<8 else "ARENA",stratum="representative" if i<4 else "conditional" if i<8 else "arena",delta=old["lanes"][LANE]["jobs"][0]["delta"]))
    write(D/"PLAN110.json",dict(games=old["games"],assets=old["assets"],exclusion_sources=hashes,lanes={LANE:dict(jobs=jobs,horizon=old["lanes"][LANE]["horizon"],prior_families=prior)},scope="Fresh canonical opening families; 8 dev, 4 arena; no reuse Origin109."))
def jobs():return read(D/"PLAN110.json")["lanes"][LANE]["jobs"]
def freeze(name,files):write(D/name,dict(files={str(Path(x)):sha(x) for x in files}))
def lockcheck(name):
    for f,h in read(D/name)["files"].items():assert sha(f)==h,f
def smoke(binary):
    j=jobs()[0];h=j["h"]
    with Session("smoke/"+binary.name,binary) as s:
        seq=s.move(h,j,"SEQ");skip=s.move(h,j,"SKIP")
        safe=s.move(h,j,"SAFE",audit=True)
        assert safe["move"]==seq["move"] and safe["calls"]<=seq["calls"]
        assert safe["receipt"]["root"]==seq["receipt"]["root"]==skip["receipt"]["root"]
        out={}
        for mode in MODES:
            z=s.move(h,j,mode,audit=True);assert z["receipt"]["root"]==seq["receipt"]["root"];out[mode]=dict(move=z["move"],calls=z["calls"],steps=len(z["receipt"].get("seq110",{}).get("steps",[])))
        return dict(seq=[seq["move"],seq["calls"]],skip=[skip["move"],skip["calls"]],modes=out)
def tail(s,j,h,actor,arm="SEQ",model=None):
    h=h.copy();rows=[]
    while True:
        side,term,censor,w=s.status(h,j)
        if term or censor:break
        z=s.move(h,j,arm if side==actor else "BASE",model if side==actor else None)
        assert z["history"]==h and z["side"]==side
        rows.append(z);h.append(z["move"])
    return dict(history=h,rows=rows,terminal=term,censor=censor,Y=s.payoff(w,actor) if term else None,own=sum(z["calls"] for z in rows if z["side"]==actor),opponent=sum(z["calls"] for z in rows if z["side"]!=actor))
def dev():
    lockcheck("DEVFREEZE110.json");out=RUN/"DEV110.jsonl.gz";tmp=Path(str(out)+".partial");assert not(out.exists() or tmp.exists())
    ct=C.Counter();order=read(D/"MUTATIONS110.json")["order"]
    with Session("dev",NEW) as s,gzip.open(tmp,"wt",compresslevel=3) as f:
      for j in jobs()[:8]:
       for role in range(2):
        h=j["h"].copy();setup_rows=[];scan=[]
        if role:
            z=s.move(h,j,"BASE");setup_rows.append(z);h.append(z["move"])
        actor,term,censor,_=s.status(h,j);qs={};tails={}
        if not(term or censor):
            for _ in range(3 if j["stratum"]=="conditional" else 1):
                b=s.move(h,j,"SKIP");scan.append(b);pair=get_pair(b["receipt"])
                if j["stratum"]=="representative" or (pair and not legacy(pair[2]) and full_cert(pair[2],pair[2],[0,0],j["delta"]) is None):
                    qs["SKIP"]=b;break
                h.append(b["move"]);side,term,censor,_=s.status(h,j)
                if term or censor:break
                z=s.move(h,j,"BASE");scan.append(z);h.append(z["move"]);side,term,censor,_=s.status(h,j)
                if term or censor:break
        if qs:
            for a in order:
                if a!="SKIP":qs[a]=s.move(h,j,a)
            seq=qs["SEQ"];assert qs["SAFE"]["move"]==seq["move"] and qs["SAFE"]["calls"]<=seq["calls"]
            for z in qs.values():
                assert z["receipt"].get("root")==seq["receipt"].get("root")
                if str(z["move"]) not in tails:tails[str(z["move"])]=tail(s,j,h+[z["move"]],actor)
        q=dict(job=j,role=role,actor=actor,root=h.copy(),setup=setup_rows,scan=scan,queries=qs,tails=tails)
        f.write(json.dumps(q,separators=(",",":"),allow_nan=False)+"\n");f.flush()
        ct.update(roles=1,selected=bool(qs),queries=len(qs),root_calls=sum(v["calls"] for a,v in qs.items() if a!="SKIP"),scan_calls=sum(v["calls"] for v in scan),setup_calls=sum(v["calls"] for v in setup_rows),tail_runs=len(tails),tail_moves=sum(len(t["rows"]) for t in tails.values()),tail_own=sum(t["own"] for t in tails.values()),tail_opp=sum(t["opponent"] for t in tails.values()))
        print("DEV",j["id"],role,[(a,z["move"],z["calls"]) for a,z in qs.items()],flush=True)
    tmp.rename(out);write(D/"DEVLOCK110.json",dict(file=str(out),sha256=sha(out),counts=dict(ct),freeze=sha(D/"DEVFREEZE110.json")))
    print("DEV_DONE",dict(ct),flush=True)
def arena():
    lockcheck("ARENAFREEZE110.json");mod=read(D/"MODEL110.json");arms=list(dict.fromkeys(["SEQ","SKIP","Q0","SAFE",mod["mode"]]))
    out=RUN/"ARENA110.jsonl.gz";tmp=Path(str(out)+".partial");assert not(out.exists() or tmp.exists());ct=C.Counter()
    with Session("arena",NEW) as s,gzip.open(tmp,"wt",compresslevel=3) as f:
        for j in jobs()[8:]:
            h=j["h"];actor=s.status(h,j)[0]
            order=[("BASE",actor)]+[(a,c) for a in arms for c in (actor,1-actor)]
            random.Random(j["seed"]+110).shuffle(order)
            for a,c in order:
                g=tail(s,j,h,c,a);g.update(job=j,actor=c,arm=a)
                f.write(json.dumps(g,separators=(",",":"),allow_nan=False)+"\n");f.flush()
                ct.update(games=1,moves=len(g["rows"]),calls=g["own"]+g["opponent"],terminal=g["terminal"],censored=not g["terminal"])
            print("ARENA",j["id"],dict(ct),flush=True)
    tmp.rename(out);write(D/"ARENALOCK110.json",dict(file=str(out),sha256=sha(out),counts=dict(ct),arms=arms,freeze=sha(D/"ARENAFREEZE110.json")))
def load(name):
    l=read(D/(name+"LOCK110.json"));assert sha(l["file"])==l["sha256"];return [json.loads(x) for x in gzip.open(l["file"],"rt")]
if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="smoke":print(json.dumps(smoke(OLD if sys.argv[2]=="old" else NEW),sort_keys=True))
    else:globals()[cmd]()
