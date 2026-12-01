"""Frozen tactical proposal diagnostic, with actual same-parent continuations."""
from paths106 import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import gzip, collections as C, time, statistics as st
import runtime106 as rt, anchor103 as parent,live95 as old
from data106 import record,load
from fit106 import nested_choice
def collect(seed):
    p=read(D/"NNPLAN106.json");jobs=[j for j in p["dev"] if j["seed"]==seed]
    _,m,_=old.load();ctx=old.nn_setup();path=RUN/f"TACTICAL106_{seed}.jsonl.gz";tmp=path.with_suffix(path.suffix+".partial")
    assert not tmp.exists() and not path.exists()
    ct=C.Counter()
    with rt.Native(old.load_eval(seed)) as s,gzip.open(tmp,"wt",compresslevel=3) as f:
        for j in jobs:
            h=j["history"];assert old.outcome(h) is None
            t=time.perf_counter_ns();rec=s.paid(h,seed,"PAID_PRIOR",ctx,audit=True);e=rt.eligible(rec)
            q=dict(job=j,receipt=rec);ct.update(roots=1,root_calls=rec["actual_nn"])
            if e is not None:
                snap,cs=e;q.update(snapshot=snap,candidates=cs)
                gs=[parent.continuation(s,h,seed,ctx,m,a) for a in cs];q["continuations"]=gs
                ct.update(eligible=1,tactical_eligible=int(len(cs)==3),games=len(cs),
                          calls=sum(row["calls"] for g in gs for row in g["rows"]))
            q["wall_ns"]=time.perf_counter_ns()-t
            f.write(json.dumps(q,separators=(",",":"),allow_nan=False)+"\n");f.flush()
        assert s.ev.rows==s.checked==ct["calls"]+ct["root_calls"]
    tmp.rename(path);return dict(seed=seed,file=str(path),sha256=sha(path),counts=dict(ct))
def run():
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context("spawn")) as pool:files=list(pool.map(collect,(41,101,211)))
    ct=C.Counter()
    for f in files:ct.update(f["counts"])
    assert ct["roots"]==32 and ct["root_calls"]+ct["calls"]<=155264
    write(D/"TACTICAL_LOCK106.json",dict(files=files,counts=dict(ct),plan=sha(D/"NNPLAN106.json"),binary=sha(rt.BIN),source=sha(__file__)))
    print("TACTICAL106",dict(ct),flush=True)
def audit():
    import audit_main100 as oracle
    from data106 import candidate
    lock=read(D/"TACTICAL_LOCK106.json");p=read(D/"NNPLAN106.json");by={j["family"]:j for j in p["dev"]};data=[];new=[];seen=set();counts=C.Counter()
    for z in lock["files"]:
        assert sha(z["file"])==z["sha256"];local=C.Counter()
        for q in map(json.loads,gzip.open(z["file"],"rt")):
            j=q["job"];assert j==by[j["family"]] and j["family"] not in seen;seen.add(j["family"])
            rec=q["receipt"];h=j["history"];seed=j["seed"];e=rt.eligible(rec)
            assert rec["history"]==h and rec["move"] not in h and rec["actual_nn"]==rec["physical_nn"]
            local.update(roots=1,root_calls=rec["actual_nn"])
            if e is None:
                assert "continuations" not in q;continue
            s,cs=e;assert cs==q["candidates"] and s==q["snapshot"] and candidate(s,rec["move"])==cs
            gs=q["continuations"];assert len(gs)==len(cs) and len(set(cs))==len(cs)
            ys=[];cc=[]
            for a,g in zip(cs,gs):
                hh=h+[a];board,hh,w=oracle.replay(hh,7,4);assert hh==h+[a]
                actor=1-2*(len(h)%2);assert g["actor"]==actor
                for row in g["rows"]:
                    side=1-2*(len(hh)%2)
                    assert w is None and row["history"]==hh and row["side"]==side and row["arm"]==("PAID_PRIOR" if side==actor else "B32")
                    assert row["calls"]==row["receipt"]["physical_nn"]
                    w=oracle.play_one(board,hh,row["move"],7,4)
                assert hh==g["history"] and w is not None and w==g["winner"]
                assert g["own_calls"]==sum(row["calls"] for row in g["rows"] if row["side"]==actor)
                ys.append(actor*w);cc.append(g["own_calls"])
            u=[y-.01*c for y,c in zip(ys,cc)]
            for i,r in enumerate(cs[1:],1):new.append(record(s,j,cs[0],r,[gs[0],gs[i]]))
            data.append(dict(family=j["family"],seed=seed,history=h,candidates=cs,Y=ys,C=cc,U=u,old_headroom=max(u[:2])-u[0],new_headroom=max(u)-u[0],increment=max(u)-max(u[:2]),payoff_increment=max(ys)-max(ys[:2]),wall_ns=q["wall_ns"]))
            local.update(eligible=1,tactical_eligible=int(len(cs)==3),games=len(cs),calls=sum(row["calls"] for g in gs for row in g["rows"]))
        assert dict(local)==z["counts"];counts.update(local)
    assert len(seen)==32 and dict(counts)==lock["counts"]
    assert all(x["increment"]>=-1e-14 for x in data)
    n=len(data);tot=lambda k:sum(x[k] for x in data)
    # Keep denominator of all 32 preselected roots; bypasses contribute zero expansion.
    s=dict(eligible=n,tactical_eligible=counts["tactical_eligible"],mean_old_headroom=tot("old_headroom")/n if n else 0.,mean_new_headroom=tot("new_headroom")/n if n else 0.,mean_increment=tot("increment")/n if n else 0.,unconditional_increment=tot("increment")/32,improved_payoff_contexts=sum(x["payoff_increment"]>0 for x in data),positive_increment=sum(x["increment"]>1e-12 for x in data),rows=data)
    s["pilot_gate"]=s["mean_increment"]>=.02 and s["improved_payoff_contexts"]>=2
    oldrows,_=load();assert not {r["family"] for r in oldrows}&{r["family"] for r in new}
    combined=oldrows+new;cfgs=read(D/"MUTATIONS106.json")["configs"]
    choice,signals=nested_choice(combined,cfgs,True);bh=max(cfgs,key=lambda n:(signals[n],n))
    write(D/"TACTICAL_MODEL106.json",dict(rows=combined,config=cfgs[bh],id=bh,selector_inner=choice,inner=signals,scope="Exploratory hurdle fit on historical + new development labels; includes prior and tactical labels, no fresh arena outcomes."))
    write(D/"TACTICAL_AUDIT106.json",dict(counts=dict(counts),result=s,lock=sha(D/"TACTICAL_LOCK106.json"),model=sha(D/"TACTICAL_MODEL106.json"),scope="Actual continuation oracle under fixed PAID_PRIOR vs B32; dev only."))
    print("TACTICAL_AUDIT106",dict(counts),{k:v for k,v in s.items() if k!="rows"},"model",choice,bh,flush=True)
if __name__=="__main__":{"run":run,"audit":audit}[sys.argv[1]]()
