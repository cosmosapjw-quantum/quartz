"""Frozen Hex7 same-evaluator paid-root experiments; no production policy changes."""
from checkpoint109 import *
import os,random,gzip,collections as C,time,statistics as st
import paid109 as p
sys.path.insert(0,str(P108))
import runtime108_fixed as rt
rt.RUN=RUN;rt.BIN=RUN/"quartz_multigame109"
import experiment108 as e108
e108.rt=rt
LANE="hex7_mohex";PRICE=p.PRICE
OLD=ROOT.parent/"quartz_origin107_search_run_20261201/quartz_multigame107";NEW=RUN/"quartz_multigame109"
ACTIVE=None
def setup():
    m=rt.setup_generic();m.PLAN=D/"PLAN109.json"
    if getattr(m,"paid109_ready",False):return m
    req=m.request;inspect=m.inspect
    def request(h,j,arm,audit=False):
        q=req(h,j,arm,audit)
        if ACTIVE is not None and arm=="SEQ50":q["paid109"]=ACTIVE.copy()
        return q
    def inspection(game,h,j,r,arm,audit=False):
        if ACTIVE is None or arm!="SEQ50":return inspect(game,h,j,r,arm,audit)
        s=m.br.replay(game,h,j["fen"])
        assert r["move"] in s.legal_actions()
        if r["route"] in ("WIN1","SOLE"):
            assert r["calls"]==r["visits"]==0
            return inspect(game,h,j,r,arm,audit)
        root=r["root"];pair=get_pair(r)
        if pair is None:
            assert r["move"]==r["original"] and r["calls"]==root["evaluator_calls"];return
        z=r.get("paid109");assert z is not None,"missing paid109 receipt"
        b,c,old=pair;feat=p.features(old,len(root["candidates"]))
        f=ACTIVE["feature"];cell=feat["global_" if f=="global" else f]
        cert,reason=p.cert(old,j["delta"],1.)
        buy=cert is None and bool(ACTIVE["buy_mask"]&(1<<cell))
        assert z["old"]==[list(t) for t in old] and z["incumbent"]==b and z["rival"]==c
        assert z["cell"]==cell and z["certificate"]==cert and z["reason"]==reason and z["buy"]==buy
        if buy:
            assert r["calls"]-root["evaluator_calls"]==r["resident100"]["extra"];inspect(game,h,j,r,arm,audit)
        else:
            assert "resident100" not in r and r["calls"]==root["evaluator_calls"] and r["move"]==([b,c][cert] if cert is not None else b)
    m.request=request;m.inspect=inspection;m.paid109_ready=True
    return m
def get_pair(r):
    root=r.get("root")
    if not root:return None
    b=r["original"];ed={e["move"]:e["n"] for e in root["edges"]}
    options=[c for c in root["candidates"] if c[0]!=b]
    if not options:return None
    c=max(options,key=lambda c:(ed.get(c[0],0),c[1],-c[0]))[0]
    return b,c,p.stats(root,b,c)
class Session(rt.Session):
    def __init__(self,tag,binary=NEW):super().__init__(LANE,tag);self.binary=binary
    def __enter__(self):
        self.cwd=Path.cwd();os.chdir(self.work)
        self.m=setup();self.s=self.m.Quartz(self.lane,binary=self.binary)
        self.horizon=read(D/"PLAN109.json")["lanes"][LANE]["horizon"]
        self.s.__enter__();return self
    def move(self,h,j,arm,models=None,audit=False):
        global ACTIVE
        if arm!="ADAPT":return super().move(h,j,arm,models,audit)
        assert models is not None and ACTIVE is None
        side,term,censor,_=self.status(h,j);assert not(term or censor)
        t=time.perf_counter_ns();ACTIVE=models
        try:
            v=self.s.query(h.copy(),j,"SEQ50",audit=audit)
            q=self.m.request(h.copy(),j,"SEQ50",audit);q["n"]=self.s.g.num_distinct_actions()
        finally:ACTIVE=None
        z=v.get("paid109",{});chosen=("BUY" if z.get("buy") else "CERT"+str(z["certificate"]) if z.get("certificate") is not None else "SKIP")
        return dict(move=v["move"],calls=v["calls"],visits=v["visits"],side=side,history=h.copy(),arm=arm,chosen=chosen,receipt=v,request=q,cpu_ns=sum(v[k] for k in ("python_cpu_ns","rust_cpu_ns","external_cpu_ns")),wall_ns=time.perf_counter_ns()-t,controller_cpu_ns=z.get("controller_ns",0))
def plan():
    m=rt.setup_generic()
    old=read(P108/"MULTIPLAN108.json");game=m.br.pyspiel.load_game(old["games"]["hex7"])
    src=[Path(x) for x in old["exclusion_sources"]]+[P108/"MULTIPLAN108.json",P108.parent/"quartz_origin107_search_20261201/MULTIPLAN107.json"]
    used=set(); hashes={}
    for path in src:
        if not path.exists():raise FileNotFoundError(path)
        d=read(path);hashes[str(path)]=sha(path)
        for ll in (LANE,"hex7_rollout"):
            for j in d.get("lanes",{}).get(ll,{}).get("jobs",[]):
                used.add(m.canonical("hex7",m.br.replay(game,j["h"],j.get("fen"))))
        used.update(d.get("canonical_exclusion",{}).get("hex7",{}).get("prior_canonical_keys",[]))
    prior=len(used);rng=random.Random(2026120110903);jobs=[]
    for i,L in enumerate([10,17,24,31,14,21,28,35,13,20,27,34]):
        while True:
            h=m.historical.random_history(game,rng,L,False);s=m.br.replay(game,h,None);fam=m.canonical("hex7",s)
            if not s.is_terminal() and fam not in used:break
        used.add(fam)
        jobs.append(dict(id=i,lane=LANE,h=h,fen=None,seed=rng.randrange(2**63),family=fam,split="DEV" if i<8 else "ARENA",stratum="representative" if i<4 else "conditional" if i<8 else "arena",delta=old["lanes"][LANE]["jobs"][0]["delta"]))
    write(D/"PLAN109.json",dict(games=old["games"],assets=old["assets"],exclusion_sources=hashes,lanes={LANE:dict(jobs=jobs,horizon=old["lanes"][LANE]["horizon"],prior_families=prior)},scope="Frozen 8 development + 4 prospective arena board families; random opening family canonical exclusion."));print("FROZEN",prior,len(jobs),flush=True)
def jobs():return read(D/"PLAN109.json")["lanes"][LANE]["jobs"]
def freeze(name,files):
    write(D/name,dict(files={str(Path(x)):sha(x) for x in files}))
def lockcheck(name):
    for f,h in read(D/name)["files"].items():assert sha(f)==h,f
def smoke(binary):
    job=jobs()[0];h=job["h"]
    with Session("smoke/"+binary.name,binary) as s:
        a=s.move(h,job,"SEQ");b=s.move(h,job,"SKIP")
        rt.paircheck(LANE,a,b)
        pair=get_pair(b["receipt"]);assert pair is not None
        x=s.move(h,job,"ADAPT",dict(feature="joint",buy_mask=0))
        y=s.move(h,job,"ADAPT",dict(feature="joint",buy_mask=15))
        assert x["receipt"]["root"]==y["receipt"]["root"]==b["receipt"]["root"]
        assert y["move"]==a["move"] and y["calls"]<=a["calls"]
        assert x["calls"]==b["calls"]
        return dict(root=pair,seq=[a["move"],a["calls"]],skip=[b["move"],b["calls"]],adapt0=[x["move"],x["calls"],x["chosen"]],adapt15=[y["move"],y["calls"],y["chosen"]])
def devrole(s,j,h,role,setup_rows):
    h=h.copy();actor,term,censor,_=s.status(h,j);scan=[];selected=None
    for _ in range(3 if j["stratum"]=="conditional" else 1):
        if term or censor:break
        assert s.status(h,j)[0]==actor
        b=s.move(h,j,"SKIP");scan.append(b);pair=get_pair(b["receipt"])
        # Eligibility determined solely from the already-paid prefix, before SEQ readout or any continuation.
        if pair is not None:
            bb,rr,old=pair;cert,reason=p.cert(old,j["delta"],1.)
        else:cert,reason=0,"proof_or_sole"
        if j["stratum"]=="representative" or cert is None:
            selected=b;break
        h.append(b["move"]);side,term,censor,_=s.status(h,j)
        if term or censor:break
        z=s.move(h,j,"BASE");scan.append(z);h.append(z["move"]);side,term,censor,_=s.status(h,j)
    q=dict(job=j,role=role,actor=actor,setup=setup_rows,scan=scan,selected=selected is not None)
    if selected is None:return q
    b=selected;a=s.move(h,j,"SEQ");rt.paircheck(LANE,a,b)
    tails={}
    for move in dict.fromkeys((a["move"],b["move"])):tails[str(move)]=e108.tail(s,j,h+[move],actor)
    x,y=tails[str(a["move"])],tails[str(b["move"])]
    q.update(root=h.copy(),seq=a,skip=b,tails=tails,exposed=cert is None,precertificate=cert,prereason=reason)
    if x["terminal"] and y["terminal"]:
        q["label"]=dict(family=j["family"],stratum=j["stratum"],cell=a["context"]["cell"],progress=a["context"]["progress"],Y=y["Y"]-x["Y"],local=b["calls"]-a["calls"],tail=y["own"]-x["own"],exposed=cert is None,changed=a["move"]!=b["move"])
    else:q["label"]=None
    return q
def counts(q):
    c=C.Counter(roles=1,selected=int(q["selected"]),scan_queries=len(q["scan"]),scan_calls=sum(z["calls"] for z in q["scan"]),setup_calls=sum(z["calls"] for z in q["setup"]))
    if not q["selected"]:return c
    c.update(paired_queries=1,paired_calls=q["seq"]["calls"],tail_runs=len(q["tails"]),tail_moves=sum(len(t["rows"]) for t in q["tails"].values()),tail_own_calls=sum(t["own"] for t in q["tails"].values()),tail_opp_calls=sum(t["opponent"] for t in q["tails"].values()),complete=int(q["label"] is not None),changed=int(q["seq"]["move"]!=q["skip"]["move"]),exposed=int(q["exposed"]))
    return c
def dev():
    lockcheck("DEVFREEZE109.json");out=RUN/"DEV109.jsonl.gz";tmp=Path(str(out)+".partial")
    assert not(out.exists() or tmp.exists());cs=C.Counter()
    with Session("dev") as s,gzip.open(tmp,"wt",compresslevel=3) as f:
        for j in jobs()[:8]:
            h=j["h"].copy()
            for role in range(2):
                prefix=h.copy();setup_rows=[]
                if role:
                    if s.status(prefix,j)[1]:continue
                    z=s.move(prefix,j,"BASE");setup_rows.append(z);prefix.append(z["move"])
                    if s.status(prefix,j)[1]:
                        q=dict(job=j,role=role,actor=1-s.status(h,j)[0],setup=setup_rows,scan=[],selected=False,terminal_before_pair=True)
                        cs.update(counts(q));f.write(json.dumps(q,separators=(",",":"))+"\n");continue
                q=devrole(s,j,prefix,role,setup_rows);cs.update(counts(q));f.write(json.dumps(q,separators=(",",":"),allow_nan=False)+"\n");f.flush()
                print("DEV",j["id"],role,q.get("label"),flush=True)
    tmp.rename(out);write(D/"DEVLOCK109.json",dict(file=str(out),sha256=sha(out),counts=dict(cs),freeze=sha(D/"DEVFREEZE109.json")))
    print("DEV_DONE",dict(cs),flush=True)
def get_dev():
    lk=read(D/"DEVLOCK109.json");assert sha(lk["file"])==lk["sha256"]
    return [json.loads(l) for l in gzip.open(lk["file"],"rt")]
def arena():
    lockcheck("ARENAFREEZE109.json");model=read(D/"MODEL109.json")["runtime"];out=RUN/"ARENA109.jsonl.gz";tmp=Path(str(out)+".partial");assert not(out.exists() or tmp.exists());cs=C.Counter()
    with Session("arena") as s,gzip.open(tmp,"wt",compresslevel=3) as f:
        for j in jobs()[8:]:
            h=j["h"];actor=s.status(h,j)[0]
            order=[("BASE",actor)]+[(a,c) for a in ("SEQ","SKIP","ADAPT") for c in (actor,1-actor)]
            random.Random(j["seed"]+109).shuffle(order)
            for arm,c in order:
                g=e108.tail(s,j,h,c,arm,model if arm=="ADAPT" else None)
                g.update(job=j,actor=c,arm=arm)
                f.write(json.dumps(g,separators=(",",":"),allow_nan=False)+"\n");f.flush()
                cs.update(games=1,moves=len(g["rows"]),calls=g["own"]+g["opponent"],terminal=int(g["terminal"]),censored=int(not g["terminal"]))
            print("ARENA",j["id"],dict(cs),flush=True)
    tmp.rename(out);write(D/"ARENALOCK109.json",dict(file=str(out),sha256=sha(out),counts=dict(cs),freeze=sha(D/"ARENAFREEZE109.json")))
if __name__=="__main__":
    op=sys.argv[1]
    if op=="smoke":print(json.dumps(smoke(OLD if sys.argv[2]=="old" else NEW),sort_keys=True))
    else:globals()[op]()
