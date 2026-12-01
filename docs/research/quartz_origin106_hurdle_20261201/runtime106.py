"""Live parent readout adapter: no extra evaluator calls for free rival nomination."""
from paths106 import *
import native103, native101, live95 as old, anchor103 as parent
import bridge91, time
from unittest.mock import patch
from data106 import candidate,feature,record
from hurdle106 import Hurdle,score
BIN=ROOT.parent/"quartz_origin105_reply_run_20261201/mcts_native105"
ARMS=("PAID_PRIOR","HURDLE_R","HURDLE_T")
class Native(native101.NativeResident):
    def __init__(self,ev,bin=BIN):
        (RUN/"native").mkdir(exist_ok=True)
        with patch.object(bridge91,"T",RUN/"native"),patch.object(bridge91.native58,"T",RUN/"native"):
            super().__init__(ev,bin=bin)
def eligible(rec):
    tr=rec.get("readout101",{}).get("trace",[])
    if not tr or tr[-1]["k"]!=0 or tr[-1]["go"]:return None
    s=rec["prefix87"]["trace"][-1]
    assert s["k"]==0 and rec["actual_nn"]==1 and s["physical"]==1 and rec["visits"]==0
    b=rec["move"];cs=candidate(s,b)
    return (s,cs) if cs else None
def decide(rec,seed,arm,model):
    b=rec["move"];e=eligible(rec)
    if e is None or arm=="PAID_PRIOR":return b,dict(parent=b,eligible=e is not None,options=[],chosen=b)
    s,cs=e;opts=[]
    for r in (cs[1:] if arm=="HURDLE_T" else cs[1:2]):
        q=model.predict(feature(s,seed,b,r));opts.append(dict(move=r,**q))
    best=max(opts,key=lambda x:(x["risk_score"],-x["move"])) if opts else None
    chosen=best["move"] if best and score(best) else b
    assert chosen in cs
    return chosen,dict(parent=b,eligible=True,candidates=cs,options=opts,chosen=chosen)
def move(s,h,arm,seed,ctx,m,models):
    if arm=="B32":return old.nn_move(s,h,arm,seed,ctx,m)
    rec=s.paid(h,seed,"PAID_PRIOR",ctx,audit=True);t=time.process_time_ns();w=time.perf_counter_ns()
    a,z=decide(rec,seed,arm,models.get(arm))
    cpu=time.process_time_ns()-t;wall=time.perf_counter_ns()-w
    assert a not in h and rec["move"]==z["parent"]
    return dict(move=a,calls=rec["actual_nn"],visits=rec["visits"],cap=rec["cap"],route=rec["kind"],arm=arm,history=h.copy(),
        cpu_ns=rec["cpu_ns"]+cpu,controller_cpu_ns=cpu,wall_ns=rec["wall_ns"]+wall,receipt=rec,controller106=z)
def models():
    f=read(D/"FREE_MODEL106.json");t=read(D/"TACTICAL_MODEL106.json")
    return {"HURDLE_R":Hurdle(f["rows"],f["config"]),"HURDLE_T":Hurdle(t["rows"],t["config"])}
