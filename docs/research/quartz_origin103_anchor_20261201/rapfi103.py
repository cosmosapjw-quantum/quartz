"""Origin103 Rapfi same-evaluator strength arena and family-level analysis."""
from paths103 import *
import collections as C
import gzip
import multiprocessing as mp
import random
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
import live95 as old
import verify_external102 as verify

E=old.safe.e
BIN=ROOT.parent/"quartz_origin102_information_run_20261201/mcts_native102";WORK=RUN/"rapfi"
PLAN=D/"RAPFIPLAN103.json";FREEZE=D/"RAPFIFREEZE103.json"
ARMS=("D100","H50","IFULL50","SEQ50")
PRICE=.002;SEED=2026120110371
def plan():
    assert not FREEZE.exists()
    prior,locks=E.historical()
    sources={str(ROOT/x["path"]):x["sha256"] for x in locks}
    def collect(x):
        if isinstance(x,list):
            for item in x:collect(item)
        elif isinstance(x,dict):
            for k,v in x.items():
                if k in ("opening","history","final_history","h") and isinstance(v,list) and len(v)>=6:
                    h=v[:6]
                    if all(type(a) is int and 0<=a<225 for a in h) and len(set(h))==6:prior.add(E.family(h))
                elif k not in ("board","features","policy"):collect(v)
    files=sorted({p for pat in ("quartz_*/PLAN*.json","quartz_*/RAPFI_PLAN*.json","quartz_*/A1_PLAN*.json","quartz_*/HISTORY_PLAN*.json") for p in D.parent.glob(pat) if p.parent!=D})
    for p in files:
        n=len(prior);collect(read(p))
        if len(prior)>n or p==P101/"PLAN101.json":sources[str(p)]=sha(p)
    collect(read(P102/"RAPFIPLAN102.json"));sources[str(P102/"RAPFIPLAN102.json")]=sha(P102/"RAPFIPLAN102.json")
    prev=read(P101/"PLAN101.json")
    assert all(j["family"] in prior and E.family(j["opening"])==j["family"] for j in prev["rapfi"])
    rng=random.Random(2026120110303);seen=set(prior);jobs=[];rejects=C.Counter()
    for i in range(16):
        while True:
            x,y=rng.randrange(4,11),rng.randrange(4,11)
            h=rng.sample([15*r+c for r in range(x-2,x+3) for c in range(y-2,y+3)],6)
            f=E.family(h)
            if f in seen:rejects["duplicate_canonical"]+=1;continue
            if E.replay(h,"freestyle")[2] is not None:rejects["terminal"]+=1;continue
            break
        seen.add(f);jobs.append(dict(id=i,opening=h,family=f,seed=rng.randrange(2**63),color_order=rng.sample([1,-1],2),split="ARENA"))
    assert len(seen-prior)==16
    write(PLAN,dict(jobs=jobs,arms=ARMS,baseline="B128",families=16,planned_games=144,prior_count=len(prior),
          prior_keys=sorted(prior),sources=sources,exclusion="D4 opening occupancy and actor through first six plies, including Origin101; no outcome filtering",
          rejects=dict(rejects),seed=2026120110303,assets=prev["rapfi_assets"],bridge=str(E.BRIDGE),
          bridge_sha256=sha(E.BRIDGE),price=PRICE,bootstrap_draws=8192,bootstrap_seed=SEED))
    print("RAPFIPLAN103",len(prior),len(sources),sha(PLAN),flush=True)

class Server(old.safe.Server):
    """Keep the existing request/close protocol, log locally and use one worker."""
    def __init__(self,binary=BIN):
        env=dict(os.environ,QUARTZ_RAPFI_EVAL_EXE=str(E.BRIDGE),QUARTZ_RAPFI_EVAL_WEIGHT=str(E.W),RAYON_NUM_THREADS="1",QUARTZ_DISABLE_QIPC_SHM="1")
        self.err=open(WORK/f"server_{os.getpid()}.stderr.log","a")
        self.p=subprocess.Popen(["nice","-n","5",str(binary),"--server"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                        stderr=self.err,env=env,start_new_session=True,bufsize=0,cwd=WORK)
        self.buf=b"";self.clocks=[]
        try:
            response=self.request(dict(cmd="research_rapfi_shared_open"))
            assert response["status"]=="OPEN" and response["ready"]=="250615 mix9svq freestyle15"
            kids=Path(f"/proc/{self.p.pid}/task/{self.p.pid}/children").read_text().split()
            assert len(kids)==1
            self.clocks=[E.clock(self.p.pid),E.clock(int(kids[0]))]
        except BaseException:self.abort();raise

def move(s,h,j,arm,audit=False,delta=None,guard=True):
    side=1-2*(len(h)%2)
    if arm=="B128":
        q=dict(cmd="research_rapfi_k36",history=h.copy(),seed=E.seed(j,len(h)),cap=128,horizons=None,lock=False,trace=False)
    else:
        assert arm in ARMS
        opt=dict(delta=(.5 if arm in ("H50","IFULL50","SEQ50") else 1.) if delta is None else delta,guard=guard,audit=audit,mask=15)
        if arm in ("H50","IFULL50","SEQ50"):opt["guard_delta"]=1.
        if arm in ("IFULL50","SEQ50"):opt["completion102"]="full" if arm=="IFULL50" else "early"
        q=dict(cmd="research_rapfi_k48",history=h.copy(),seed=E.seed(j,len(h)),cap=64,horizons=None,lock=True,trace=False,budget88=True,resident100=opt)
    t=time.perf_counter_ns();c=time.process_time_ns();res=s.request(q)
    cpu=time.process_time_ns()-c;wall=time.perf_counter_ns()-t
    assert "error" not in res,res
    if arm=="B128":old.safe.verify(res,q)
    else:verify.verify_rap(res,q)
    return dict(move=res["best"],calls=res.get("physical_nn",res["NN_calls"]),visits=res["visits"],side=side,history=h.copy(),
                route=res["cause"],cpu_ns=cpu+sum(res["cpu_ns"]),python_cpu_ns=cpu,rust_cpu_ns=res["cpu_ns"][0],external_cpu_ns=res["cpu_ns"][1],
                wall_ns=wall,receipt=res,request=q,arm=arm)

def game(s,j,color,arm):
    h=j["opening"].copy();rows=[]
    while True:
        _,side,w=E.replay(h,"freestyle")
        if w is not None:break
        row=move(s,h,j,arm if side==color else "B128")
        assert row["side"]==side and row["move"] not in h
        rows.append(row);h.append(row["move"])
    return dict(job=j,arm=arm,color=color,winner=w,history=h,rows=rows)

def smoke():
    p=read(P101/"PLAN101.json");rows=[];proof=None
    src=ROOT.parent/"quartz_origin101_native_run_20261201/evidence/RAPFI101_0.jsonl.gz"
    with gzip.open(src,"rt") as f:
        for line in f:
            game=json.loads(line)
            for row in game["rows"]:
                if row["arm"]!="B128" and row["calls"]==0:
                    proof=(game["job"],row["history"]);break
            if proof:break
    assert proof
    with Server() as s:
        for j in p["rapfi"][:2]:
            for d in (0.,.5,1.):
                rs=[move(s,j["opening"],j,a,True,d,False) for a in ("IFULL50","SEQ50")]
                verify.compare(rs[0]["receipt"],rs[1]["receipt"],"best","physical_nn");rows.extend(rs)
            rows.extend(move(s,j["opening"],j,a) for a in ("B128","D100","H50"))
        j,h=proof
        for a in ("IFULL50","SEQ50"):
            row=move(s,h,j,a);assert row["calls"]==row["visits"]==0;rows.append(row)
    raw=WORK/"preflight.json.gz"
    with gzip.open(raw,"wt") as f:json.dump(rows,f,allow_nan=False)
    write(D/"RAPFISMOKE103.json",dict(scope="Origin101 roots only",old_plan=sha(P101/"PLAN101.json"),proof_source=sha(src),
               queries=len(rows),calls=sum(v["calls"] for v in rows),proof_queries=2,raw=str(raw),sha256=sha(raw),binary=sha(BIN),status="PASS"))
    print("RAPFISMOKE103",len(rows),flush=True)

def freeze():
    p=read(PLAN);assert read(D/"RAPFISMOKE103.json")["status"]=="PASS"
    files={Path(__file__),Path(verify.__file__),D/"paths103.py",BIN,PLAN,Path(p["bridge"]),D/"RAPFISMOKE103.json",P101/"PLAN101.json",
           D/"CODE_CONTRACT103.md",D/"THEORY103.md",ROOT/"Cargo.toml",ROOT/"Cargo.lock"}
    files.update(ROOT/x for x in ("src/mcts/four_axis.rs","src/mcts_server/rapfi_k36.rs","src/bin/quartz_multigame_decomp.rs"))
    for a in p["assets"]:assert sha(a["path"])==a["sha256"];files.add(Path(a["path"]))
    assert sha(E.BRIDGE)==p["bridge_sha256"] and any(Path(a["path"])==E.W for a in p["assets"])
    for module in list(sys.modules.values()):
        path=getattr(module,"__file__",None)
        if path:
            path=Path(path).resolve()
            if path.is_file() and path.suffix==".py" and ROOT in path.parents:files.add(path)
    z=dict(files={str(f):sha(f) for f in sorted(files)},workers=2,planned_games=144,baseline="B128",arms=ARMS)
    if FREEZE.exists():assert read(FREEZE)==json.loads(json.dumps(z))
    else:write(FREEZE,z)
    print("RAPFIFREEZE103",sha(FREEZE),len(files),flush=True)

def check(launch=False):
    frozen=read(FREEZE)
    for f,h in frozen["files"].items():assert sha(f)==h,f
    if launch:
        z=read(D/"ARENA_LAUNCH103.json")
        assert z["stage"]=="C06" and z["authorized_bounded_games"]==1584 and z["rapfi_freeze"]==sha(FREEZE)

def worker(i):
    check(True);j=read(PLAN)["jobs"][i];out=WORK/f"RAPFI103_{i:02d}.jsonl.gz";lock=WORK/f"LOCK_{i:02d}.json"
    if lock.exists():
        z=read(lock);assert z["sha256"]==sha(out) and z["freeze"]==sha(FREEZE);return z
    tmp=out.with_name(out.name+".partial")
    assert not tmp.exists() and not out.exists(),"Preserve partial run for diagnosis"
    turns=[("B128",1)]+[(a,c) for a in ARMS for c in j["color_order"]]
    random.Random(2026120110310+i).shuffle(turns);ct=C.Counter()
    with Server() as s,gzip.open(tmp,"xt",compresslevel=3) as f:
        for a,c in turns:
            g=game(s,j,c,a);f.write(json.dumps(g,separators=(",",":"),allow_nan=False)+"\n");f.flush()
            ct.update(games=1,moves=len(g["rows"]),calls=sum(r["calls"] for r in g["rows"]))
    tmp.rename(out)
    z=dict(family=j["family"],id=i,file=str(out),counts=dict(ct),sha256=sha(out),freeze=sha(FREEZE))
    write(lock,z);print("RAPFI103_DONE",i,dict(ct),flush=True);return z
def run():
    check(True)
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context("spawn")) as ex:locks=list(ex.map(worker,range(16)))
    assert sum(x["counts"]["games"] for x in locks)==144
    write(D/"RAPFILOCK103.json",dict(files=locks,freeze=sha(FREEZE)))

def bb(values):
    rng=random.Random(SEED);samples=[]
    for _ in range(8192):
        ws=[rng.expovariate(1.) for _ in values]
        samples.append(sum(w*v for w,v in zip(ws,values))/sum(ws))
    samples.sort()
    def quantile(q):
        pos=q*(len(samples)-1);k=int(pos)
        return samples[k]+(pos-k)*(samples[min(k+1,len(samples)-1)]-samples[k])
    return dict(draws=len(samples),seed=SEED,n_families=len(values),mean=sum(values)/len(values),
                q025=quantile(.025),median=quantile(.5),q975=quantile(.975),
                probability_positive=sum(x>0 for x in samples)/len(samples))

def audit():
    check();p=read(PLAN);locks=read(D/"RAPFILOCK103.json")["files"]
    assert [v["id"] for v in locks]==list(range(16))
    byarm={a:[] for a in ("B128",*ARMS)};events=C.Counter();tr=C.Counter();tot=C.Counter();outcomes={a:C.Counter() for a in byarm}
    resources={a:C.Counter() for a in byarm}
    for lock in locks:
        i=lock["id"];j=p["jobs"][i];data={};paths={};local=C.Counter()
        assert lock["freeze"]==sha(FREEZE) and sha(lock["file"])==lock["sha256"]
        with gzip.open(lock["file"],"rt") as f:
            for line in f:
                g=json.loads(line);a=g["arm"];color=g["color"];k=(a,color)
                assert k not in data and g["job"]==j
                h=j["opening"].copy();own=0;total=0
                for row in g["rows"]:
                    _,side,w=E.replay(h,"freestyle");assert w is None
                    role=a if color==side else "B128"
                    assert row["side"]==side and row["history"]==h and row["arm"]==role
                    res=row["receipt"];q=row["request"];z=res.get("resident100",{})
                    assert row["calls"]==res.get("physical_nn",res["NN_calls"])
                    if role=="B128":
                        assert q["cmd"]=="research_rapfi_k36" and q["cap"]==128 and not q["lock"]
                        old.safe.verify(res,q)
                    else:
                        assert q["cmd"]=="research_rapfi_k48" and q["cap"]==64 and q["lock"]
                        opt=q["resident100"];assert opt.get("completion102")=={"SEQ50":"early","IFULL50":"full"}.get(role)
                        assert opt["guard"] and opt["delta"]==(.5 if role in ("H50","IFULL50","SEQ50") else 1.) and opt.get("guard_delta")==(1. if role in ("H50","IFULL50","SEQ50") else None)
                        verify.verify_rap(res,q)
                    assert row["move"]==res["best"] and row["move"] not in h
                    assert q["history"]==h and q["seed"]==E.seed(j,len(h))
                    if side==color or a=="B128":
                        own+=row["calls"]
                        for field in ("cpu_ns","wall_ns","python_cpu_ns","rust_cpu_ns","external_cpu_ns","visits"):
                            resources[a][field]+=row[field]
                        if z and not z.get("inactive"):
                            events[a+":active"]+=1
                            events[a+":forced_visits"]+=z.get("forced_visits",0 if z["skipped"] else 4)
                            events[a+":early"]+=int(z.get("early",False))
                            events[a+":extra_calls"]+=z["extra"]
                    h.append(row["move"]);total+=row["calls"]
                _,_,winner=E.replay(h,"freestyle")
                assert winner is not None and h==g["history"] and winner==g["winner"]
                data[k]=(winner*color,own);paths[k]=h
                outcomes[a][{-1:"loss",0:"draw",1:"win"}[winner*color]]+=1
                local.update(games=1,moves=len(g["rows"]),calls=total)
        assert dict(local)==lock["counts"];tot.update(local)
        for c in (1,-1):
            tr["role_pairs"]+=1;tr["equal_history"]+=paths["IFULL50",c]==paths["SEQ50",c]
            tr["equal_payoff"]+=data["IFULL50",c][0]==data["SEQ50",c][0]
        for a in byarm:
            if a=="B128":y=0.;calls=data["B128",1][1]/2.
            else:y,calls=(sum(data[a,c][k] for c in (1,-1))/2 for k in (0,1))
            byarm[a].append(dict(id=i,family=j["family"],payoff=y,own_calls=calls,utility=y-PRICE*calls))
    assert tot["games"]==144
    contrasts={}
    for a,b in [(a,"B128") for a in ARMS]+[("SEQ50","IFULL50"),("IFULL50","D100"),("H50","D100")]:
        families=[dict(id=x["id"],family=x["family"],**{k:x[k]-y[k] for k in ("payoff","own_calls","utility")}) for x,y in zip(byarm[a],byarm[b])]
        contrasts[a+"-"+b]=dict(families=families,**{k:bb([x[k] for x in families]) for k in ("payoff","own_calls","utility")})
    write(D/"RAPFIAUDIT103.json",dict(arms=byarm,contrasts=contrasts,outcomes=outcomes,counts=tot,events=events,
            resources=resources,resources_scope="Candidates own turns across both roles. B128 totals cover the single physical selfmirror, both colors.",
            trajectories=tr,analysis_unit="opening family, both roles averaged, one physical zero-sum selfmirror",
            price=PRICE,bootstrap_seed=SEED,bootstrap_draws=8192,freeze=sha(FREEZE)))
    print("RAPFIAUDIT103",dict(tot),dict(tr),flush=True)

if __name__=="__main__":
    command=sys.argv[1]
    {"plan":plan,"smoke":smoke,"freeze":freeze,"run":run,"audit":audit}[command]()
