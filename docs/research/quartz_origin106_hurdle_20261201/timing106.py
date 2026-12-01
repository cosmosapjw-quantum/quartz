"""Serial paired timing on historical or development roots, never training evidence."""
from paths106 import *
import statistics as st,random
def plan():
    t=read(D/"TACTICAL_AUDIT106.json")["result"]["rows"]
    nn=[r for seed in (41,101,211) for r in sorted([x for x in t if x["seed"]==seed],key=lambda x:x["family"])[:2]]
    assert len(nn)==6
    mp=read(P103/"MULTIPLAN103.json");rp=read(P103/"RAPFIPLAN103.json")
    jobs={k:dict(v["jobs"][-1],delta=read(D/"MULTIPLAN106.json")["lanes"][k]["jobs"][0]["delta"]) for k,v in mp["lanes"].items()}
    jobs["rapfi"]=dict(rp["jobs"][0],delta=read(D/"RAPFIPLAN106.json")["jobs"][0]["delta"])
    write(D/"TIMING_PLAN106.json",dict(nn=nn,external=jobs,rounds=3,warmup_round=0,order_seed=10608,source=sha(D/"ARENA_FREEZE106.json"),scope="Historical/development roots; selection by seed and family only. Serial. Shared host. No strength weight."))
def check():
    p=read(D/"TIMING_PLAN106.json");assert p["source"]==sha(D/"ARENA_FREEZE106.json");return p
def row(r,arm,rep,root,cpu=None,calls=None):
    return dict(arm=arm,rep=rep,root=root,move=r["move"],calls=r["calls"] if calls is None else calls,cpu_ns=r["cpu_ns"] if cpu is None else cpu,wall_ns=r["wall_ns"],controller_cpu_ns=r.get("controller_cpu_ns"))
def order(arms,seed):
    a=list(arms);random.Random(seed).shuffle(a);return a
def nn():
    import runtime106 as rt,live95 as old
    p=check();_,m,_=old.load();ctx=old.nn_setup();models=rt.models();out=[]
    for seed in (41,101,211):
        with rt.Native(old.load_eval(seed)) as s:
            for i,x in enumerate([z for z in p["nn"] if z["seed"]==seed]):
                for rep in range(3):
                    zz={}
                    for arm in order(rt.ARMS,p["order_seed"]+seed*100+i*10+rep):
                        zz[arm]=rt.move(s,x["history"],arm,seed,ctx,m,models)
                        out.append(row(zz[arm],arm,rep,str(seed)+":"+x["family"]))
                    assert len({r["move"] for r in zz.values()})==1 and len({r["calls"] for r in zz.values()})==1
    write(RUN/"TIMING_NN106.json",out);print("NN_TIMING",len(out),flush=True)
def generic():
    import external106 as e
    p=check();m=e.generic_setup();out={}
    for lane in e.GENERIC:
        j=p["external"][lane];scratch=RUN/"timing"/lane;scratch.mkdir(parents=True,exist_ok=True);os.chdir(scratch);rr=[]
        with m.Quartz(lane) as q:
            for rep in range(3):
                zz={}
                for arm in order(e.ARMS,p["order_seed"]+rep):
                    z=q.query(j["h"],j,arm,audit=True);zz[arm]=z
                    cpu=sum(z[k] for k in ("python_cpu_ns","rust_cpu_ns","external_cpu_ns"))
                    rr.append(row(z,arm,rep,lane,cpu=cpu))
                m.verification.compare(zz["IFULL50"],zz["SEQ50"],"move","calls")
        out[lane]=rr
    write(RUN/"TIMING_MULTI106.json",out);print("GENERIC_TIMING",sum(map(len,out.values())),flush=True)
def rapfi():
    import rapfi103 as r
    p=check();j=p["external"]["rapfi"];r.WORK=RUN/"timing"/"rapfi";r.WORK.mkdir(parents=True,exist_ok=True);out=[]
    with r.Server() as s:
        for rep in range(3):
            zz={}
            for arm in order(("IFULL50","SEQ50"),p["order_seed"]+rep):
                z=r.move(s,j["opening"],j,arm,audit=True,delta=j["delta"]);zz[arm]=z
                out.append(row(z,arm,rep,"rapfi"))
            r.verify.compare(zz["IFULL50"]["receipt"],zz["SEQ50"]["receipt"],"best","physical_nn")
    write(RUN/"TIMING_RAPFI106.json",out);print("RAPFI_TIMING",len(out),flush=True)
def summarize():
    groups={"nn":read(RUN/"TIMING_NN106.json"),"rapfi":read(RUN/"TIMING_RAPFI106.json"),**read(RUN/"TIMING_MULTI106.json")}
    o={}
    for lane,rows in groups.items():
        used=[r for r in rows if r["rep"]>0];o[lane]=dict(queries=len(rows),used=len(used),arms={})
        for a in sorted({r["arm"] for r in rows}):
            z=[r for r in used if r["arm"]==a]
            o[lane]["arms"][a]=dict(n=len(z),cpu_ms=st.median(r["cpu_ns"] for r in z)/1e6,wall_ms=st.median(r["wall_ns"] for r in z)/1e6,calls=st.mean(r["calls"] for r in z),controller_cpu_ms=st.median(r["controller_cpu_ns"] for r in z)/1e6 if all(r["controller_cpu_ns"] is not None for r in z) else None)
        base="PAID_PRIOR" if lane=="nn" else "IFULL50";d={(r["root"],r["rep"],r["arm"]):r for r in used}
        o[lane]["contrasts"]={}
        for a in o[lane]["arms"]:
            if a==base:continue
            pairs=[(r,d[r["root"],r["rep"],base]) for r in used if r["arm"]==a]
            o[lane]["contrasts"][a]=dict(n=len(pairs),same_move=all(x["move"]==y["move"] for x,y in pairs),cpu_delta_ms=st.median((x["cpu_ns"]-y["cpu_ns"])/1e6 for x,y in pairs),wall_delta_ms=st.median((x["wall_ns"]-y["wall_ns"])/1e6 for x,y in pairs),saved_calls=sum(y["calls"]-x["calls"] for x,y in pairs))
    write(D/"TIMING106.json",dict(groups=o,total_queries=sum(x["queries"] for x in o.values()),measured=sum(x["used"] for x in o.values()),plan=sha(D/"TIMING_PLAN106.json"),raw={f:sha(RUN/f) for f in ("TIMING_NN106.json","TIMING_MULTI106.json","TIMING_RAPFI106.json")},scope="Serial paired timing at fixed historical roots; warmup excluded; small panel, shared host; no weight update."))
    print(read(D/"TIMING106.json"),flush=True)
if __name__=="__main__":{"plan":plan,"nn":nn,"generic":generic,"rapfi":rapfi,"summarize":summarize}[sys.argv[1]]()
