"""Serial historical-root cost measurement, not prospective strength evidence."""
from paths107 import *
import random,statistics as st
def ordered(arms,seed):
    z=list(arms);random.Random(seed).shuffle(z);return z
def row(lane,root,rep,a,v):
    cpu=v.get("cpu_ns")
    if not isinstance(cpu,(float,int)):cpu=sum(v[k] for k in ("python_cpu_ns","rust_cpu_ns","external_cpu_ns"))
    return dict(lane=lane,root=root,rep=rep,arm=a,calls=v.get("actual_nn",v.get("calls")),move=v["move"],cpu_ns=cpu,wall_ns=v["wall_ns"])
def nn():
    import runtime107 as rt,live95 as old
    out=[];ctx=old.nn_setup();rs=read(D/"NN_SMOKE107.json")["rows"]
    for seed in (41,101,211):
        with rt.Native(old.load_eval(seed)) as s:
            for i,j in enumerate(rs):
                if j["seed"]!=seed:continue
                for rep in range(3):
                    for a in ordered(("PAID_PRIOR","B8","B32","B64"),107000+10*i+rep):
                        h=j["history"];v=s.paid(h,seed,"PAID_PRIOR",ctx,audit=True) if a=="PAID_PRIOR" else s.nominate(h,int(a[1:]))
                        out.append(row("nn",i,rep,a,v))
    return out
def generic():
    import external107 as e
    m=e.setup();last=read(P106/"MULTIPLAN106.json");out=[]
    for i,lane in enumerate(e.GENERIC):
        j=dict(last["lanes"][lane]["jobs"][0],lane=lane);scratch=RUN/"timing"/lane;scratch.mkdir(parents=True,exist_ok=True);os.chdir(scratch)
        with m.Quartz(lane,binary=e.GENBIN) as q:
            for rep in range(3):
                vs={}
                for a in ordered(e.ARMS,107100+i*10+rep):
                    v=q.query(j["h"],j,a,audit=True);vs[a]=v;out.append(row(lane,0,rep,a,v))
                m.verification.compare(vs["IFULL50"],vs["SEQ50"],"move","calls")
    return out
def rapfi():
    import external107 as e,rapfi103 as r
    j=read(P106/"RAPFIPLAN106.json")["jobs"][0];r.WORK=RUN/"timing"/"rapfi";r.WORK.mkdir(parents=True,exist_ok=True);out=[]
    with r.Server() as s:
        for rep in range(3):
            for a in ordered(("B128","SEQ64","SKIP64"),107200+rep):
                out.append(row("rapfi",0,rep,a,e.rapmove(s,j["opening"],j,a,audit=True)))
    return out
def summary():
    raw=[x for k in ("nn","generic","rapfi") for x in read(RUN/f"TIMING107_{k}.json")];groups={}
    for v in raw:
        assert v["calls"]>=0 and v["cpu_ns"]>=0 and v["wall_ns"]>=0
        if v["rep"]:groups.setdefault((v["lane"],v["arm"]),[]).append(v)
    assert len(raw)==123 and sum(map(len,groups.values()))==82
    out={}
    for (lane,a),rs in groups.items():
        out.setdefault(lane,{})[a]=dict(n=len(rs),calls=st.mean(r["calls"] for r in rs),median_cpu_ms=st.median(r["cpu_ns"] for r in rs)/1e6,median_wall_ms=st.median(r["wall_ns"] for r in rs)/1e6)
    for lane in out:
        if lane not in ("nn","rapfi"):
            x={(r["rep"],r["arm"]):r for r in raw if r["lane"]==lane and r["rep"]}
            out[lane]["paired_wall_delta_ms"]=st.median((x[k,"SEQ50"]["wall_ns"]-x[k,"IFULL50"]["wall_ns"])/1e6 for k in (1,2))
    write(D/"TIMING107.json",dict(queries=len(raw),measured=82,warmup=41,summary=out,files={k:sha(RUN/f"TIMING107_{k}.json") for k in ("nn","generic","rapfi")},scope="One warm-up per root/arm, two measured repetitions, deterministic randomized ordering, shared host; separate timing from game strength, no strength weight."))
    print(json.dumps(out),flush=True)
if __name__=="__main__":
    k=sys.argv[1]
    if k=="summary":summary()
    else:
        out=globals()[k]();write(RUN/f"TIMING107_{k}.json",out);print(k,len(out),flush=True)
