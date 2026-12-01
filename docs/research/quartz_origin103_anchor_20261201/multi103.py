"""Origin103 external-game arena: interleaved paired acquisition on fixed evaluators."""
from paths103 import *
P100=D.parent/"quartz_origin100_divergent_20261201"
import argparse
import collections as C
import copy
import gzip
import math
import multiprocessing as mp
import random
import re
import subprocess
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import multi100 as previous
import multi98 as historical
from multiplan99 import GAMES
import verify_external102 as verification

br=previous.br
MG=previous.MG
NEW=ROOT.parent/"quartz_origin102_information_run_20261201/quartz_multigame_resident102"
OLD=ROOT.parent/"quartz_origin101_native_run_20261201/quartz_multigame_resident101"
PLAN=D/"MULTIPLAN103.json"
FREEZE=D/"MULTIFREEZE103.json"
ARMS=("D100","H50","IFULL50","SEQ50")
ROOT_ARMS=("B32","PL32",*ARMS)
LANES=("chess","go5","hex_rollout","hex_mohex","go9","hex7_rollout","hex7_mohex")
GO_RESET=previous.GO_RESET
save=previous.save
gamekey=previous.gamekey
semantic=previous.semantic
Evaluator=previous.Evaluator
terminal_status=previous.terminal_status

def request(h,j,arm,audit=False):
    assert arm in ROOT_ARMS
    q=dict(cmd="search",h=h,n=None,cap=32,lock=arm!="B32",
           proof="none" if arm=="B32" else "generic",post=False,
           seed=j["seed"],target98="none")
    if arm in ARMS:
        q["resident100"]=dict(delta=.5 if arm in ("H50","IFULL50","SEQ50") else 1.,guard=True,
                              audit=audit,mask=15)
        if arm in ("H50","IFULL50","SEQ50"):q["resident100"]["guard_delta"]=1.
        if arm in ("IFULL50","SEQ50"):q["resident100"]["completion102"]="full" if arm=="IFULL50" else "early"
    return q

class Quartz:
    def __init__(self,lane,binary=NEW,tag="new"):
        self.lane=lane
        self.g=br.pyspiel.load_game(read(PLAN)["games"][gamekey(lane)])
        self.ev=Evaluator(lane,tag)
        self.err=open(Path.cwd()/(tag+"_native.stderr.log"),"ab")
        self.p=subprocess.Popen([str(binary)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                stderr=self.err,text=True,bufsize=1)
    close=previous.Quartz.close
    __enter__=previous.Quartz.__enter__
    __exit__=previous.Quartz.__exit__
    def query(self,h,j,arm,audit=False):
        sroot=br.replay(self.g,h,j["fen"])
        assert not sroot.is_terminal()
        start=time.perf_counter_ns();cp=time.process_time_ns()
        rp=br.cpu(self.p);ep=br.cpu(self.ev.e.p) if self.ev.e else 0
        counts=C.Counter();cache={}
        s0=br.initial(self.g,j["fen"]);first=s0.current_player()
        def state(hist):
            key=tuple(hist)
            if key not in cache:
                if not key:s=s0.clone()
                elif key[:-1] in cache:
                    s=cache[key[:-1]][0].clone()
                    assert not s.is_terminal() and key[-1] in s.legal_actions()
                    s.apply_action(key[-1])
                else:s=br.replay(self.g,hist,j["fen"])
                i=(first+len(key))%2
                assert s.is_terminal() or s.current_player()==i
                cache[key]=(s,len(cache)+1,i)
            return cache[key]
        def send(v):
            self.p.stdin.write(json.dumps(v,separators=(",",":"),allow_nan=False)+"\n")
            self.p.stdin.flush()
        q=request(h,j,arm,audit);q["n"]=self.g.num_distinct_actions()
        send(q)
        while True:
            line=self.p.stdout.readline()
            if not line:raise RuntimeError(f"Native EOF rc={self.p.poll()} lane={self.lane}")
            r=json.loads(line)
            if "error" in r:raise RuntimeError(r)
            typ=r["type"]
            if typ=="result":break
            s,ident,i=state(r["h"])
            if typ=="state":
                counts["rule_requests"]+=1;terminal=s.is_terminal()
                send(dict(id=ident,player=1-2*i,legal=[] if terminal else s.legal_actions(),
                          terminal=terminal,value=s.returns()[i] if terminal else 0.))
            elif typ=="eval":
                assert r["player"]==1-2*i and r["legal"]==s.legal_actions()
                counts["evaluator_calls"]+=1
                value,work=self.ev.evaluate(self.g,s,r["h"],r["legal"],j["fen"])
                counts["inner_work"]+=work;send(value)
            else:raise RuntimeError(typ)
        assert r["move"] in sroot.legal_actions()
        assert r["calls"]==counts["evaluator_calls"]
        r.update(wall_ns=time.perf_counter_ns()-start,
                 python_cpu_ns=time.process_time_ns()-cp,
                 rust_cpu_ns=br.cpu(self.p)-rp,
                 external_cpu_ns=br.cpu(self.ev.e.p)-ep if self.ev.e else 0,
                 rule_requests=counts["rule_requests"],inner_work=counts["inner_work"],
                 inner_work_unit=self.ev.work)
        inspect(self.g,h,j,r,arm,audit)
        return r

def inspect(game,h,j,r,arm,audit=False):
    state=br.replay(game,h,j["fen"])
    assert not state.is_terminal() and r["move"] in state.legal_actions()
    if r["route"] in ("WIN1","SOLE"):
        assert r["calls"]==r["visits"]==0 and arm!="B32"
        if r["route"]=="WIN1":
            child=state.child(r["move"])
            assert child.is_terminal() and child.returns()[state.current_player()]==1
        else:assert len(state.legal_actions())==1
        return
    root=r["root"]
    assert root["root_n"]==r["visits"]<=32
    assert root["evaluator_calls"]<=r["visits"]+1
    assert r["original"]==root["best"]
    if arm in ("B32","PL32"):
        assert r["calls"]==root["evaluator_calls"] and r["move"]==r["original"]
    else:
        q=request(h,j,arm,r["resident100"]["audit"])
        verification.verify_generic(r,q)
    assert r["calls"]<=37

def root_verify(game,j,rs):
    base=rs["PL32"]
    for arm,r in rs.items():
        inspect(game,j["h"],j,r,arm)
        if arm!="B32":
            assert r["visits"]==base["visits"] and r["original"]==base["original"]
            assert r.get("root")==base.get("root")
    pooled,hybrid=rs["D100"],rs["H50"]
    assert pooled["calls"]==hybrid["calls"]
    assert pooled["inner_work"]==hybrid["inner_work"]
    if "resident100" in pooled:
        a,b=pooled["resident100"],hybrid["resident100"]
        for key in ("old","new","bounds","skipped","extra","block_calls",
                    "root_n_before","root_n_after","nn_before","nn_after"):
            assert a[key]==b[key],(key,a[key],b[key])
        assert a["intervals"]==b["guard_intervals"]
        if a["skipped"]:assert pooled["move"]==hybrid["move"]
    verification.compare(rs["IFULL50"],rs["SEQ50"],"move","calls")

def board_grid(game,state):
    k=game
    if k=="chess":
        fields=str(state).split()
        assert len(fields)==6
        rows=[]
        for row in fields[0].split("/"):
            cells=[]
            for c in row:
                cells.extend("."*int(c) if c.isdigit() else c)
            assert len(cells)==8;rows.append(cells)
        return rows
    if k.startswith("go"):
        n=9 if k=="go9" else 5
        rows=[list(m.group(1)) for line in str(state).splitlines()
              if (m:=re.fullmatch(r"\s*\d+\s+([XO+]+)",line))]
        assert len(rows)==n and all(len(row)==n for row in rows)
        return rows
    n=7 if k=="hex7" else 5
    cells=[c for c in str(state) if c in "xo."]
    assert len(cells)==n*n
    return [cells[i*n:(i+1)*n] for i in range(n)]

def canonical(game,state):
    grid=board_grid(game,state);n=len(grid)
    flip=lambda x:[list(reversed(row)) for row in x]
    rot=lambda x:[list(row) for row in zip(*x[::-1])]
    flat=lambda x:"".join("".join(row) for row in x)
    variants=[]
    if game.startswith("hex"):
        variants=[flat(grid),flat(rot(rot(grid)))]
    else:
        for _ in range(4):
            variants.extend([flat(grid),flat(flip(grid))]);grid=rot(grid)
    raw=json.dumps([game,state.current_player(),min(variants)],separators=(",",":"))
    return hashlib.sha256(raw.encode()).hexdigest()

def plan_sources():
    return [
        P102/"MULTIPLAN102.json",
        P101/"MULTIPLAN101.json",
        P100/"MULTIPLAN100.json",
        D.parent/"quartz_origin99_resident_20261130/MULTIPLAN99.json",
        D.parent/"quartz_origin98_target_20261130/MULTI_PLAN98.json",
        D.parent/"quartz_origin98_target_20261130/chess_repair/MULTI_PLAN98.json",
        MG/"evidence/generic/PLAN.json",
        MG/"evidence/go_reset/PLAN.json",
        MG/"evidence/mohex/PLAN.json",
    ]

def make_plan():
    assert not FREEZE.exists(),"Frozen plan cannot be regenerated."
    rng=random.Random(2026120110302)
    previous_plans={str(p):read(p) for p in plan_sources()}
    lanes={};exclusions={};identity_sources={}
    for lane in LANES:
        if lane=="hex_mohex":
            lanes[lane]=copy.deepcopy(lanes["hex_rollout"]);continue
        if lane=="hex7_mohex":
            lanes[lane]=copy.deepcopy(lanes["hex7_rollout"]);continue
        k=gamekey(lane);game=br.pyspiel.load_game(GAMES[k])
        used=set();old_ids=set();source_counts={}
        for path,oldplan in previous_plans.items():
            ct=0
            for ll in (lane,k) if lane!=k else (lane,):
                if ll not in oldplan["lanes"]:continue
                for job in oldplan["lanes"][ll]["jobs"]:
                    h,fen=job["h"],job.get("fen")
                    s=br.replay(game,h,fen)
                    old_ids.add((tuple(h),fen));used.add(canonical(k,s));ct+=1
            source_counts[path]=ct
        old_keys=sorted(used);jobs=[];rejected=C.Counter()
        def add(h,fen=None,stratum=""):
            s=br.replay(game,h,fen)
            assert not s.is_terminal()
            family=canonical(k,s)
            if family in used or (tuple(h),fen) in old_ids:
                rejected["canonical_or_exact_duplicate"]+=1;return False
            used.add(family)
            jobs.append(dict(id=len(jobs),h=h,fen=fen,seed=rng.randrange(2**63),
                             family=family,stratum=stratum))
            return True
        if lane=="chess":
            def make_fen(w,b,piece,pos):
                parts=[]
                for rank in range(7,-1,-1):
                    row="";empty=0
                    for file in range(8):
                        char={w:"K",b:"k",pos:piece}.get((file,rank))
                        if char:
                            if empty:row+=str(empty);empty=0
                            row+=char
                        else:empty+=1
                    if empty:row+=str(empty)
                    parts.append(row)
                return "/".join(parts)+" w - - 0 1"
            for piece in ("Q","R"):
                target=len(jobs)+4
                while len(jobs)<target:
                    w,b,pos=rng.sample(list(product(range(8),repeat=2)),3)
                    if max(abs(w[0]-b[0]),abs(w[1]-b[1]))<=1:rejected["adjacent_kings"]+=1;continue
                    if pos[0]==b[0] or pos[1]==b[1]:rejected["initial_file_rank_check"]+=1;continue
                    if piece=="Q" and abs(pos[0]-b[0])==abs(pos[1]-b[1]):rejected["initial_diagonal_check"]+=1;continue
                    fen=make_fen(w,b,piece,pos)
                    s=br.replay(game,[],fen)
                    if s.is_terminal():rejected["terminal"]+=1;continue
                    for a in s.legal_actions():
                        child=s.child(a)
                        if not child.is_terminal():
                            for a2 in child.legal_actions():child.child(a2).is_terminal()
                    add([],fen,"K"+piece+"K")
        else:
            lengths={"go5":[8,12,16,20,24,28,32,36],
                     "go9":[24,32,40,48,56,64,72,80],
                     "hex5":[4,6,8,10,12,14,16,18],
                     "hex7":[10,14,18,22,26,30,34,38]}[k]
            for i,length in enumerate(lengths):
                while True:
                    h=historical.random_history(game,rng,length,False)
                    if add(h,stratum="earlier" if i<4 else "later"):break
        assert len(jobs)==8 and len({j["family"] for j in jobs})==8
        assert not(set(j["family"] for j in jobs)&set(old_keys))
        lanes[lane]=dict(jobs=jobs,game_ids=list(range(8)),shards=[[i] for i in range(8)],
                         horizon={"chess":96,"go5":100,"go9":160,"hex5":25,"hex7":49}[k])
        exclusions[k]=dict(prior_canonical_keys=old_keys,prior_raw_identities=len(old_ids),
                           source_job_counts=source_counts,rejected=dict(rejected),new_keys=[j["family"] for j in jobs])
    assets=read(P100/"MULTIPLAN100.json")["assets"]
    assert all(sha(path)==value for path,value in assets.items())
    plan=dict(schema="multiplan103_v1",lanes=lanes,arms=list(ARMS),games=GAMES,assets=assets,
              seed=2026120110302,prices={lane:.01 for lane in LANES},
              bootstrap_draws=8192,bootstrap_seed=2026120110371,
              source_at_generation=sha(Path(__file__)),
              exclusion_sources={p:sha(p) for p in previous_plans},
              canonical_exclusion=exclusions,planned_games=504,
              family_scope="Board+player symmetry exclusion; conservative grouping across repetition/ko histories, not a Markov-state equivalence claim.",
              scope="Same evaluator perpair; frozen rules/assets; no pooling Hex evaluator twins; horizon censor kept; H50 has pooledguard andhalfreadout.")
    plan["shard_count"]=sum(len(x["shards"]) for x in lanes.values())
    assert plan["shard_count"]==56
    save(PLAN,plan)
    print("MULTIPLAN103",[(lane,len(p["jobs"])) for lane,p in lanes.items()],flush=True)

def check_freeze():
    frozen=read(FREEZE)
    for path,h in frozen["files"].items():assert sha(path)==h,("freeze mismatch",path)
    return frozen

def freeze():
    plan=read(PLAN)
    assert plan["arms"]==list(ARMS) and plan["planned_games"]==504
    files={PLAN,Path(__file__),D/"CODE_CONTRACT103.md",D/"THEORY103.md",D/"MULTISMOKE103.json",P101/"verify_guard101.py",D/"audit_multi103.py",P102/"verify_external102.py",D/"paths103.py",
           P100/"multi100.py",P100/"paths100.py",P100/"verify100.py",P100/"verify_api100.py",
           MG/"bridge.py",NEW,OLD,ROOT/"Cargo.lock"}
    files.update(Path(path) for path in plan["assets"])
    # Native source changes are recorded by the native owner's exact manifest.
    manifest=D/"SOURCE_PATHS103.json"
    if manifest.exists():
        files.add(manifest)
        files.update(ROOT/path for path in ("src/mcts/four_axis.rs","src/bin/quartz_multigame_decomp.rs"))
    else:
        files.update(ROOT/"src"/p for p in ["mcts/four_axis.rs","bin/quartz_multigame_decomp.rs"])
    # Freeze the loaded project Python dependency closure as well.
    for module in list(sys.modules.values()):
        p=getattr(module,"__file__",None)
        if p:
            p=Path(p).resolve()
            if p.is_file() and p.suffix==".py" and ROOT in p.parents:files.add(p)
    for path,h in plan["assets"].items():assert sha(path)==h
    frozen=dict(schema="multifreeze103_v1",files={str(p):sha(p) for p in sorted(files)},
                same_evaluator_per_pair=True,go_reset=GO_RESET,
                planned_games=504,max_workers=6,shards_per_lane=8,
                native_sha256=sha(NEW),old_native_sha256=sha(OLD),
                scope="Opt-in interleaved certificate; source andanalysis frozen beforeoutcomes; no defaultpromotion.")
    if FREEZE.exists():assert read(FREEZE)==frozen
    else:save(FREEZE,frozen)
    print("MULTIFREEZE103",sha(FREEZE),len(frozen["files"]),flush=True)

def smoke():
    plan=read(P101/"MULTIPLAN101.json");out=dict(schema="multismoke103_v1",source=str(P101/"MULTIPLAN101.json"),lanes={})
    cwd=Path.cwd();queries=0;calls=0
    try:
        for lane,lp in plan["lanes"].items():
            where=RUN/"multigame"/"smoke"/lane;where.mkdir(parents=True,exist_ok=True);os.chdir(where)
            jobs=[lp["jobs"][i] for i in (0,4)]
            rows=[]
            with Quartz(lane) as q,Quartz(lane,OLD,"old") as old:
                for job in jobs:
                    arms=list(ROOT_ARMS);random.Random(job["seed"]).shuffle(arms)
                    rs={a:q.query(job["h"],job,a) for a in arms}
                    root_verify(q.g,job,rs);queries+=len(rs);calls+=sum(x["calls"] for x in rs.values())
                    for a in ("B32","D100","H50"):
                        prior=old.query(job["h"],job,a)
                        assert semantic(rs[a])==semantic(prior),(lane,job["id"],a)
                        queries+=1;calls+=prior["calls"]
                    for a in ("D100","H50","IFULL50","SEQ50"):
                        full=q.query(job["h"],job,a,audit=True)
                        for key in ("move","calls","visits","route","original","root"):
                            assert full.get(key)==rs[a].get(key),(lane,job["id"],a,key)
                        queries+=1;calls+=full["calls"]
                    rows.append(dict(job=job,arms=rs))
            out["lanes"][lane]=rows
            print("MULTISMOKE103",lane,flush=True)
        out.update(status="PASS",native_queries=queries,evaluator_calls=calls,
                   native_sha256=sha(NEW),source_sha256=sha(Path(__file__)))
        save(D/"MULTISMOKE103.json",out)
    finally:os.chdir(cwd)
    print("MULTISMOKE103_DONE",queries,calls,flush=True)

def lane_path(lane,shard):return RUN/"multigame"/f"MULTI103_{lane}_s{shard}.jsonl.gz"
def lane_lock(lane,shard):return D/f"MULTILOCK103_{lane}_s{shard}.json"
def play(q,j,arm,color,horizon):
    h=j["h"].copy();s=br.replay(q.g,h,j["fen"]);rows=[]
    while not s.is_terminal() and len(rows)<horizon:
        actual=arm if s.current_player()==color else "B32"
        receipt=q.query(h,j,actual)
        rows.append(dict(arm=actual,player=s.current_player(),h=h.copy(),receipt=receipt))
        h.append(receipt["move"]);s.apply_action(receipt["move"])
    terminal,censor=terminal_status(q.lane,s,h,len(rows),horizon)
    return dict(job=j,color=color,arm=arm,history=h,terminal=terminal,censor=censor,
                returns=s.returns() if terminal else None,rows=rows)

def worker(lane,shard):
    check_freeze();plan=read(PLAN);lp=plan["lanes"][lane];ids=lp["shards"][shard]
    path=lane_path(lane,shard);lock=lane_lock(lane,shard)
    if lock.exists():
        receipt=read(lock)
        assert receipt["freeze"]==sha(FREEZE) and sha(path)==receipt["sha256"]
        return receipt
    partial=path.with_name(path.name+".partial")
    assert not path.exists() and not partial.exists(),"Existing incomplete evidence must be preserved and diagnosed."
    scratch=RUN/"multigame"/"scratch"/f"{lane}_s{shard}"
    scratch.mkdir(parents=True,exist_ok=True);os.chdir(scratch)
    counts=C.Counter()
    try:
        with Quartz(lane) as q,gzip.open(partial,"wt",compresslevel=3) as output:
            def emit(row):
                output.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n");output.flush()
            for i in ids:
                j=lp["jobs"][i];arms=list(ROOT_ARMS);random.Random(j["seed"]).shuffle(arms)
                rs={a:q.query(j["h"],j,a) for a in arms};root_verify(q.g,j,rs)
                emit(dict(kind="root",job=j,arms=rs))
                counts.update(roots=1,root_queries=len(rs),diagnostic_calls=sum(x["calls"] for x in rs.values()))
                first=br.replay(q.g,j["h"],j["fen"]).current_player()
                pairs=[("B32",first)]+[(a,c) for a in ARMS for c in (first,1-first)]
                random.Random(j["seed"]+103).shuffle(pairs)
                for a,c in pairs:
                    g=play(q,j,a,c,lp["horizon"]);emit(dict(kind="game",**g))
                    counts.update(games=1,terminal=int(g["terminal"]),censored=int(not g["terminal"]),
                                  moves=len(g["rows"]),game_calls=sum(x["receipt"]["calls"] for x in g["rows"]))
                print("MULTI103_PROGRESS",lane,shard,i,dict(counts),flush=True)
        assert counts["games"]==len(ids)*9
        partial.replace(path)
        receipt=dict(lane=lane,shard=shard,game_ids=ids,file=str(path),sha256=sha(path),
                     freeze=sha(FREEZE),counts=dict(counts),status="completed")
        save(lock,receipt);print("MULTI103_DONE",lane,shard,dict(counts),flush=True)
        return receipt
    except Exception:
        save(D/f"MULTIERROR103_{lane}_s{shard}.json",dict(lane=lane,shard=shard,counts=dict(counts),
             traceback=traceback.format_exc(),partial=str(partial),sha256=sha(partial) if partial.exists() else None))
        raise

def run(workers):
    check_freeze()
    assert read(D/"MULTISMOKE103.json")["status"]=="PASS"
    launch=read(D/"ARENA_LAUNCH103.json")
    assert launch["stage"]=="C06" and launch["multi_freeze"]==sha(FREEZE)
    assert launch["authorized_bounded_games"]==1584
    results=[];errors={}
    # Long Go9 shards first; disjoint streams and single-thread engines.
    tasks=[(lane,shard) for lane in ("go9","chess","go5","hex7_mohex","hex_mohex","hex7_rollout","hex_rollout") for shard in range(8)]
    with ProcessPoolExecutor(max_workers=min(4,workers),mp_context=mp.get_context("spawn")) as executor:
        pending={executor.submit(worker,*key):key for key in tasks}
        for future in as_completed(pending):
            key=pending[future]
            try:results.append(future.result())
            except Exception as exc:errors[str(key)]=repr(exc)
    save(D/"MULTILOCK103.json",dict(files=sorted(results,key=lambda x:(x["lane"],x["shard"])),
                                  errors=errors,freeze=sha(FREEZE)))
    if errors:raise RuntimeError(errors)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["plan","smoke","freeze","run"])
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    if args.command=="plan":make_plan()
    elif args.command=="smoke":smoke()
    elif args.command=="freeze":freeze()
    else:run(args.workers)
