"""One-request online gate; native proof and resident completion untouched."""
from paths108 import *
import ctg108,time
LANES=("rapfi","go9","hex7_mohex")
PRICE={"rapfi":.002,"go9":.01,"hex7_mohex":.01}
BIN=ROOT.parent/"quartz_origin107_search_run_20261201/quartz_multigame107"
def plan(lane):
    if lane=="rapfi":return read(D/"RAPFIPLAN108.json")["jobs"]
    return read(D/"MULTIPLAN108.json")["lanes"][lane]["jobs"]
def progress(lane,h):return int(len(h)>={"rapfi":20,"go9":50,"hex7_mohex":24}[lane])
def expose(v):
    z=v["receipt"].get("resident100",{})
    return bool(z and not z.get("inactive") and z["extra"]>0)
def cell(lane,h,v,legal=None):
    if lane=="rapfi":return v["receipt"].get("resident100",{}).get("cell",-1)
    assert legal is not None;return int(legal<=16)
def model_for(lane,models):
    return models[lane] if models else dict(rows=[],config=None)
def setup_generic():
    import multi103 as m
    m.PLAN=D/"MULTIPLAN108.json"
    if getattr(m,"configured108",False):return m
    old=m.request
    games={l:m.br.pyspiel.load_game(read(m.PLAN)["games"][m.gamekey(l)]) for l in LANES[1:]}
    def request(h,j,arm,audit=False):
        q=old(h,j,arm,audit)
        if arm in ("SEQ50","PL32"):
            n=len(m.br.replay(games[j["lane"]],h,j["fen"]).legal_actions());q["cap"]=16 if n<=16 else 24
            if arm=="SEQ50":q["cap107"]=True;q["resident100"]["delta"]=j["delta"]
        return q
    m.request=request;m.configured108=True;return m
class Session:
    def __init__(self,lane,tag):
        self.lane=lane;self.tag=tag;self.models=None
        self.work=RUN/tag;self.work.mkdir(parents=True,exist_ok=True)
    def __enter__(self):
        self.cwd=Path.cwd();os.chdir(self.work)
        if self.lane=="rapfi":
            import rapfi103 as r
            r.WORK=self.work;self.r=r;self.s=r.Server()
        else:
            self.m=setup_generic();self.s=self.m.Quartz(self.lane,binary=BIN)
            self.horizon=read(D/"MULTIPLAN108.json")["lanes"][self.lane]["horizon"]
        self.s.__enter__();return self
    def __exit__(self,*a):
        try:return self.s.__exit__(*a)
        finally:os.chdir(self.cwd)
    def opening(self,j):return j["opening"].copy() if self.lane=="rapfi" else j["h"].copy()
    def status(self,h,j):
        if self.lane=="rapfi":
            _,s,w=self.r.E.replay(h,"freestyle");return s,w is not None,False,w
        s=self.m.br.replay(self.s.g,h,j["fen"])
        n=len(h)-len(j["h"])
        if not s.is_terminal() and n<self.horizon and not(self.lane=="go9" and len(h)>=240):
            return s.current_player(),False,False,None
        term,censor=self.m.terminal_status(self.lane,s,h,n,self.horizon)
        return s.current_player(),term,censor,s.returns() if term else None
    def payoff(self,w,actor):return actor*w if self.lane=="rapfi" else w[actor]
    def legal(self,h,j):
        if self.lane=="rapfi":return 225-len(h)
        return len(self.m.br.replay(self.s.g,h,j["fen"]).legal_actions())
    def move(self,h,j,arm,models=None,audit=False):
        lane=self.lane;side,term,censor,_=self.status(h,j);assert not term and not censor
        mod=model_for(lane,models);p=progress(lane,h);legal=self.legal(h,j);chosen=arm
        t=time.perf_counter_ns();c=time.process_time_ns()
        if lane=="rapfi":
            r=self.r
            if arm=="BASE":
                z=r.move(self.s,h,j,"B128",audit=audit);z.update(arm=arm,chosen="BASE",controller_cpu_ns=0,context=dict(progress=p,cell=-1));return z
            mask=15 if arm=="SEQ" else 0 if arm=="SKIP" else ctg108.mask(mod["rows"],mod["config"],p,PRICE[lane])
            q=dict(cmd="research_rapfi_k48",history=h.copy(),seed=r.E.seed(j,len(h)),cap=64,horizons=None,lock=True,trace=False,budget88=True,resident100=dict(delta=j["delta"],guard=True,audit=audit,mask=mask,guard_delta=1.,completion102="early"))
            ctrl=time.process_time_ns()-c;tt=time.perf_counter_ns();cp=time.process_time_ns();v=self.s.request(q);cpu=time.process_time_ns()-cp;wall=time.perf_counter_ns()-tt
            assert "error" not in v,v;r.verify.verify_rap(v,q)
            z=v.get("resident100",{});cl=z.get("cell",-1);chosen="SKIP" if cl>=0 and not(mask&(1<<cl)) else "SEQ"
            if chosen=="SKIP" and z:assert z.get("inactive") and z["extra"]==0
            return dict(move=v["best"],calls=v.get("physical_nn",v["NN_calls"]),visits=v["visits"],side=side,history=h.copy(),arm=arm,chosen=chosen,context=dict(progress=p,cell=cl),mask=mask,receipt=v,request=q,cpu_ns=cpu+sum(v["cpu_ns"])+ctrl,wall_ns=time.perf_counter_ns()-t,controller_cpu_ns=ctrl)
        cl=int(legal<=16);ctx=dict(progress=p,cell=cl)
        if arm=="CTG":chosen="SKIP" if ctg108.predict(mod["rows"],mod["config"],ctx,PRICE[lane])["skip"] else "SEQ"
        actual={"BASE":"B32","SEQ":"SEQ50","SKIP":"PL32"}[chosen]
        ctrl=time.process_time_ns()-c;v=self.s.query(h,j,actual,audit=audit);q=self.m.request(h.copy(),j,actual,audit)
        assert v["visits"]<=q["cap"] and v["calls"]<=q["cap"]+(5 if chosen=="SEQ" else 1)
        return dict(move=v["move"],calls=v["calls"],visits=v["visits"],side=side,history=h.copy(),arm=arm,chosen=chosen,context=ctx,receipt=v,request=q,cpu_ns=ctrl+sum(v[k] for k in ("python_cpu_ns","rust_cpu_ns","external_cpu_ns")),wall_ns=time.perf_counter_ns()-t,controller_cpu_ns=ctrl)
def paircheck(lane,a,b):
    assert a["history"]==b["history"] and a["side"]==b["side"] and a["visits"]==b["visits"]
    x,y=a["receipt"],b["receipt"]
    if lane=="rapfi":
        assert x["NN_calls"]==y["NN_calls"] and x.get("result")==y.get("result")
        assert a["calls"]-b["calls"]==x.get("resident100",{}).get("extra",0)
        assert x.get("original_move")==y.get("original_move")
    else:
        assert x.get("root")==y.get("root") and x.get("original")==y.get("original")
        assert a["calls"]-b["calls"]==x.get("resident100",{}).get("extra",0)
    assert b["calls"]<=a["calls"]
