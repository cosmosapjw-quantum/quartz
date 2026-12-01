"""Real paid search nomination; same NN and history protocol, separate restart costs."""
from paths107 import *
import runtime106 as rt, native101,live95 as old,anchor103 as parent,bridge91,time,math
from unittest.mock import patch
from data106 import candidate
BIN=RUN/"mcts_native107"
class Native(native101.NativeResident):
    def __init__(self,ev,bin=BIN):
        (RUN/"native").mkdir(exist_ok=True)
        with patch.object(bridge91,"T",RUN/"native"),patch.object(bridge91.native58,"T",RUN/"native"):
            super().__init__(ev,bin=bin)
    def nominate(self,h,cap):
        assert cap in (8,32,64);n=self.ev.rows;t=time.perf_counter_ns();c=time.process_time_ns();clock=time.clock_gettime_ns(self.clock)
        q=dict(cmd="research_gomoku7_k47",history=h.copy(),cap=cap,quartz=False,cache=True,history_encoding=True,nominee107=True)
        self.send(q);count=0
        while True:
            r=self.read()
            if r.get("type")!="k47_eval":break
            count+=1;assert r["id"]==count;self.evaluate(r,h)
        assert "error" not in r,r
        z=r["cache_receipt"];keys=[(a,b,p,tuple(m)) for a,b,p,m in z["keys"]];seen=set();hits=[]
        for i,key in enumerate(keys):
            if key in seen:hits.append(i)
            seen.add(key)
        assert count==len(seen)==self.ev.rows-n==r["physical_nn"]==z["physical"] and hits==z["hit_indices"] and len(keys)==z["logical"]
        assert r["history"]==h and r["cap"]==cap and r["move"] not in h and 0<=count<=cap+1
        if count:
            assert r["visits"]==cap and r["kind"]=="CAP"
            assert r["move"]==min(r["votes"],key=lambda v:(-v[1],v[0]))[0]
        else:assert r["visits"]==0 and r["kind"]=="CERTIFICATE"
        r.update(actual_nn=count,cpu_ns=time.process_time_ns()-c+time.clock_gettime_ns(self.clock)-clock,wall_ns=time.perf_counter_ns()-t,request=q)
        return r
def admissible(s,m):
    bd={a:(l,u) for a,l,u in s["bounds"]}
    return m in s["safe"] and bd[m][1]>-1
def gate(s,cs,name):
    p={a:v for a,n,w,v in s["edges"]};z=[p[a] for a in s["safe"]];ss=sum(z)
    z=sorted([x/ss for x in z],reverse=True) if ss else [1/len(z)]*len(z)
    entropy=-sum(q*math.log(max(q,1e-300)) for q in z)/max(1.,math.log(len(z)))
    gap=z[0]-z[1] if len(z)>1 else 1.
    gg=dict(s["geometry"])
    if name=="all":return True
    if name=="uncertain":return gap<=.1
    if name=="entropy":return entropy>=.8
    if name=="geometry":return len(cs)==3 and gg[cs[2]][0]+gg[cs[2]][2]>gg[cs[1]][0]+gg[cs[1]][2]
    if name=="disagree":return cs[0]!=max(s["safe"],key=lambda a:(p[a],-a))
    raise ValueError(name)
def choose(s,h,seed,ctx,m,policy):
    rec=s.paid(h,seed,"PAID_PRIOR",ctx,audit=True);e=rt.eligible(rec);a=rec["move"];cost=rec["actual_nn"];nom=None
    if policy is not None and e is not None:
        snap,cs=e
        if gate(snap,cs,policy["gate"]):
            nom=s.nominate(h,policy["cap"]);cost+=nom["actual_nn"]
            if admissible(snap,nom["move"]):a=nom["move"]
    return dict(move=a,calls=cost,parent=rec["move"],eligible=e is not None,receipt=rec,nominee=nom,policy=policy,
        cpu_ns=rec["cpu_ns"]+(nom["cpu_ns"] if nom else 0),wall_ns=rec["wall_ns"]+(nom["wall_ns"] if nom else 0),history=h.copy())
