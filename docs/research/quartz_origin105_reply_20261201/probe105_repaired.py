"""Bounded same-evaluator data collection and independent path/receipt checks."""
from paths105 import *
import native105 as native
import live95 as old
import gzip,math,collections,time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import anchor103 as prev
OLD=ROOT.parent/"quartz_origin103_anchor_run_20261201/mcts_native103"
class Choose:
    def __init__(self,buy):self.buy=buy
    def initial(self,s):
        self.pair=s["pair"]
        return dict(buy=True) if self.buy else dict(buy=False,move=self.pair[0])
    def observe(self,s):return self.pair[0]
def old_data():
    p=read(D/"PLAN105.json");d={}
    assert sha(P103/"CAL_LOCK103.json")==p["lock_sha"]
    for path,want in p["input_files"].items():
        assert sha(path)==want
        with gzip.open(path,"rt") as f:
            for line in f:
                q=json.loads(line)
                if "continuations" not in q:continue
                j=q["job"];d[(j["seed"],tuple(j["history"]))]=q
    assert len(d)==260
    return d
MASKS=[]
for y in range(7):
    for x in range(7):
        for dx,dy in ((1,0),(0,1),(1,1),(-1,1)):
            if 0<=x+3*dx<7 and 0<=y+3*dy<7:
                MASKS.append(sum(1<<((y+i*dy)*7+x+i*dx) for i in range(4)))
def win(s):return any(s&m==m for m in MASKS)
def immediate(a,b):
    return {i for i in range(49) if not (a|b)>>i&1 and win(a|(1<<i))}
def independent_bounds(own,opp):
    result=[]
    for m in range(49):
        if (own|opp)>>m&1:continue
        a=own|(1<<m)
        if win(a):l=u=1
        elif (a|opp).bit_count()==49:l=u=0
        elif immediate(opp,a):l=u=-1
        elif len(immediate(a,opp))>=2:l=u=1
        else:l,u=-1,1
        result.append([m,l,u])
    return result
def close(a,b):
    return abs(a-b)<=4*max(math.ulp(a),math.ulp(b))
def audit(r,j,oldrec):
    s=r["initial103"];z=r["anchor103"];b,rv=j["pair"];h=j["history"]
    assert s["pair"]==z["pair"]==[b,rv] and s["history"]==h and r["move"]==b
    # Exact original snapshot and first returns; no change of candidate or target.
    assert s==oldrec["receipt"]["initial103"]
    assert z["visits"]==oldrec["receipt"]["anchor103"]["visits"],(j,z["visits"],oldrec["receipt"]["anchor103"]["visits"])
    assert z["physical_before"]==1 and r["actual_nn"]<=5
    q=r["evaluations105"];assert len(q)==r["actual_nn"]
    ev={(x["a"],x["b"],x["p"]):x for x in q}
    assert len(ev)==len(q) # this fixed depth panel has distinct board keys
    a=sum(1<<m for m in h[::2]);bb=sum(1<<m for m in h[1::2]);p=1-2*(len(h)%2)
    paths=[]
    for v in z["visits"]:
        m=v["action"];paths.append([m]);assert v["path"]==[m] and v["before"]==[0,0.]
        aa,ab=(a|1<<m,bb) if p==1 else (a,bb|1<<m)
        if v["terminal"]:
            want=1. if win(aa if p==1 else ab) else 0.
            assert v["root_return"]==want and v["physical"]==0
        else:assert close(v["root_return"],-ev[(aa,ab,-p)]["value"])
    for v,first in zip(z["replies105"],z["visits"]):
        m=v["action"];assert m==first["action"]
        aa,ab=(a|1<<m,bb) if p==1 else (a,bb|1<<m)
        own,opp=(ab,aa) if p==1 else (aa,ab)
        if first["terminal"]:
            assert v["status"]=="terminal_child";continue
        bd=independent_bounds(own,opp);assert v["proof"]["bounds"]==bd and v["proof"]["queries"]==0
        safe=[k for k,l,u in bd if u>-1];assert safe==v["safe"]
        legal=[k for k,l,u in bd];e=ev[(aa,ab,-p)]
        assert [x[0] for x in v["priors"]]==legal and all(close(x[1],prob) for x,prob in zip(v["priors"],e["prior"]))
        if not safe:
            assert v["status"]=="all_proven_losing" and v["physical"]==v["logical"]==0
            continue
        rr=min(safe,key=lambda k:(-dict(v["priors"])[k],k))
        assert v["status"]=="observed" and v["reply"]==rr and v["path"]==[m,rr] and rr not in h+[m]
        paths.append(v["path"])
        ga,gb=(aa,ab|1<<rr) if p==1 else (aa|1<<rr,ab)
        term=win(gb if p==1 else ga) or (ga|gb).bit_count()==49
        assert v["terminal"]==term
        want=(-1. if win(gb if p==1 else ga) else 0.) if term else ev[(ga,gb,p)]["value"]
        assert close(v["root_return"],want) and v["reply_before"]==[0,0.] and v["reply_after"][0]==1 and close(v["reply_after"][1],-v["root_return"])
        assert v["before"]==first["after"] and v["after"][0]==2 and abs(v["after"][1]-first["root_return"]-v["root_return"])<=4*(math.ulp(first["root_return"])+math.ulp(v["root_return"]))
        assert v["physical"]==int(not term)
    assert paths==r["prefix87"]["paths"] and len(paths)==r["visits"]==r["cap"]
    assert r["actual_nn"]==1+sum(v["physical"] for v in z["visits"]+z["replies105"])
    assert r["cache_receipt"]["physical"]==r["actual_nn"]
def collect(seed):
    data=old_data();ctx=old.nn_setup();jobs=[j for j in read(D/"AMEND105.json")["roots"] if j["seed"]==seed]
    path=RUN/f"REPLY105_{seed}.jsonl.gz";tmp=Path(str(path)+".partial");assert not path.exists() and not tmp.exists()
    counts=collections.Counter(); reused=0
    diag=read(RUN/"DIAGNOSTIC105_RAW.json");assert sha(RUN/"DIAGNOSTIC105_RAW.json")==read(D/"AMEND105.json")["diagnostic_reuse"]["sha256"]
    with native.Native105(old.load_eval(seed)) as s,gzip.open(tmp,"wt",compresslevel=3) as out:
        for j in jobs:
            oldrec=data[seed,tuple(j["history"])]
            if j==diag["job"]:
                r=diag["receipt"];reused+=r["actual_nn"]
            else:r=s.anchored(j["history"],seed,ctx,Choose(True))
            audit(r,j,oldrec)
            counts.update(roots=1,calls=r["actual_nn"],additional=r["actual_nn"]-1,visits=r["visits"])
            for v in r["anchor103"]["replies105"]:counts[v["status"]]+=1
            g=oldrec["continuations"]
            ys=[x["actor"]*x["winner"] for x in g];cs=[x["own_calls"] for x in g]
            out.write(json.dumps(dict(job=j,receipt=r,target=dict(Y=ys,C=cs,D=ys[1]-ys[0]-.01*(cs[1]-cs[0]))),allow_nan=False,separators=(",",":"))+"\n")
            out.flush()
        assert s.ev.rows==s.checked==counts["calls"]-reused
    tmp.rename(path)
    return dict(seed=seed,file=str(path),sha256=sha(path),counts=dict(counts))
def semantic(r):
    ignore=("whole_ns","proof_ns","cpu_ns","wall_ns","wire_bytes","request_bytes","request101","anchor103","initial103","observed103","choice103","model103","evaluations105")
    return {k:v for k,v in r.items() if k not in ignore}
def smoke():
    rows=[];ctx=old.nn_setup();data=old_data()
    for seed in (41,101,211):
        # Old engine and opt-in engine run with identical frozen evaluator.
        with native.Native105(old.load_eval(seed),bin=OLD) as b,native.Native105(old.load_eval(seed)) as s:
            js=[j for j in read(D/"PLAN105.json")["roots"] if j["seed"]==seed][:2]
            for j in js:
                h=j["history"]
                x=b.paid(h,seed,"PAID_PRIOR",ctx,audit=True);y=s.anchored(h,seed,ctx,Choose(False))
                assert semantic(x)==semantic(y),(j,[k for k in semantic(x) if semantic(x)[k]!=semantic(y).get(k)])
                assert y["anchor103"]["replies105"]==[] and y["actual_nn"]==x["actual_nn"]
                rows.append(dict(job=j,old=x,new=y))
            # explicit proof bypass fixture, no eval
            h=[0,7,1,8,2,15];x=b.paid(h,seed,"PAID_PRIOR",ctx,audit=True);y=s.anchored(h,seed,ctx,Choose(False))
            assert semantic(x)==semantic(y) and x["actual_nn"]==y["actual_nn"]==0
            rows.append(dict(seed=seed,proof=h,old=x,new=y))
    p=RUN/"SMOKE105_RAW.json";write(p,rows)
    write(D/"SMOKE105.json",dict(no_buy=len(rows),proof=sum("proof" in x for x in rows),source=sha(p),binary=sha(native.BIN),old=sha(OLD)))
    print("SMOKE105",len(rows),flush=True)
def main():
    if sys.argv[1]=="smoke":return smoke()
    freeze=read(D/"FREEZE105_REPAIR.json")
    for f,h in freeze["files"].items():assert sha(f)==h,f
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context("spawn")) as ex:files=list(ex.map(collect,(41,101,211)))
    ct=collections.Counter()
    for f in files:ct.update(f["counts"])
    assert ct["roots"]==93 and ct["calls"]+15<=480 and ct["additional"]<=372
    write(D/"LOCK105.json",dict(files=files,counts=dict(ct),freeze=sha(D/"FREEZE105_REPAIR.json")))
    print("COLLECT105",dict(ct),flush=True)
if __name__=="__main__":main()
