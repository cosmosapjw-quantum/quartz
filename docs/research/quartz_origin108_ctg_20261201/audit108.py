"""Separate immutable-raw replay and accounting, using original rule adapters."""
from paths108 import *
import runtime108 as rt, collections as C, gzip, math, statistics as st
def load(lane,kind):
 n="DEVLOCK108_" if kind=="dev" else "ARENALOCK108_"
 z=read(D/f"{n}{lane}.json");files=z.get("files",[z]);out=[]
 for f in files:
  assert sha(f["file"])==f["sha256"];out.extend(json.loads(x) for x in gzip.open(f["file"],"rt"))
 return z,out
class Rules:
 def __init__(self,lane):
  self.lane=lane;self.alias_recovered=0
  if lane=="rapfi":
   import rapfi103 as r;self.r=r
  else:
   self.m=rt.setup_generic();p=read(D/"MULTIPLAN108.json")
   self.g=self.m.br.pyspiel.load_game(p["games"][self.m.gamekey(lane)]);self.horizon=p["lanes"][lane]["horizon"]
 def opening(self,j):return list(j["opening"] if self.lane=="rapfi" else j["h"])
 def state(self,h,j):
  if self.lane=="rapfi":
   _,s,w=self.r.E.replay(h,"freestyle");return s,w is not None,False,w,None
  s=self.m.br.replay(self.g,h,j["fen"]);n=len(h)-len(j["h"])
  if not s.is_terminal() and n<self.horizon and not(self.lane=="go9" and len(h)>=240):return s.current_player(),False,False,None,s
  term,censor=self.m.terminal_status(self.lane,s,h,n,self.horizon);return s.current_player(),term,censor,s.returns() if term else None,s
 def row(self,z,h,j,role,models=None,alias_end=None):
  side,term,censor,_,s=self.state(h,j);assert not term and not censor
  assert z["history"]==h and z["side"]==side and z["arm"]==role
  r=z["receipt"];q=z["request"];ctx=z["context"]
  if self.lane=="rapfi":
   assert z["move"] not in h and 0<=z["move"]<225
   if role=="BASE":self.r.old.safe.verify(r,q);assert q["cap"]==128
   else:
    self.r.verify.verify_rap(r,q);assert q["cap"]==64 and q["resident100"]["delta"]==j["delta"]
    want=15 if role=="SEQ" else 0 if role=="SKIP" else rt.ctg108.mask(models[self.lane]["rows"],models[self.lane]["config"],rt.progress(self.lane,h),rt.PRICE[self.lane])
    assert z["mask"]==q["resident100"]["mask"]==want
   assert z["calls"]==r.get("physical_nn",r["NN_calls"]) and z["move"]==r["best"]
  else:
   actual={"BASE":"B32","SEQ":"SEQ50","SKIP":"PL32"}[z["chosen"]]
   if role=="CTG":
    model=models[self.lane];want="SKIP" if rt.ctg108.predict(model["rows"],model["config"],ctx,rt.PRICE[self.lane])["skip"] else "SEQ"
    assert z["chosen"]==want
   else:assert z["chosen"]==role
   assert z["move"] in s.legal_actions()
   expected=self.m.request(h,j,actual,False)
   if q["h"]!=h:
    assert alias_end is not None and q["h"]==alias_end and alias_end[:len(h)]==h
    self.alias_recovered+=1
   assert dict(q,h=h)==expected
   self.m.inspect(self.g,h,j,r,actual);assert z["calls"]==r["calls"] and z["move"]==r["move"]
  return z["move"]
 def payoff(self,w,actor):return actor*w if self.lane=="rapfi" else w[actor]
 def tail(self,g,h,j,actor,arm,models=None):
  h=h.copy();own=opp=0
  for z in g["rows"]:
   side,term,censor,_,_=self.state(h,j);assert not term and not censor
   m=self.row(z,h,j,arm if side==actor else "BASE",models,alias_end=g["history"] if models is None else None)
   if side==actor:own+=z["calls"]
   else:opp+=z["calls"]
   h.append(m)
  _,term,censor,w,_=self.state(h,j)
  assert (term,censor,h,own,opp)==(g["terminal"],g["censor"],g["history"],g["own"],g["opponent"])
  assert g["Y"]==(self.payoff(w,actor) if term else None)
def dev(lane):
 rules=Rules(lane);lk,qs=load(lane,"dev");jobs=rt.plan(lane)[:8];ct=C.Counter();labels=[]
 from fit108 import labelcheck
 from experiment108 import devcounts
 for j,q in zip(jobs,qs):
  assert j==q["job"];h=rules.opening(j);actor=rules.state(h,j)[0];assert actor==q["actor"]
  scans=q["scan"];own_scans=0;scan_end=q["root"] if q["selected"] else (scans[-1]["history"]+[scans[-1]["move"]] if scans else h)
  for i,z in enumerate(scans):
   side,term,censor,_,_=rules.state(h,j);assert not term and not censor
   role="SEQ" if side==actor else "BASE";own_scans+=role=="SEQ";m=rules.row(z,h,j,role,alias_end=scan_end)
   if q["selected"] and i==len(scans)-1:
    assert h==q["root"] and role=="SEQ" and z==q["seq"];break
   if role=="SEQ" and j["stratum"]=="conditional":assert not rt.expose(z)
   h.append(m)
  assert own_scans<=(1 if j["stratum"]=="representative" else 6)
  if q["selected"]:
   a,b=q["seq"],q["skip"];rules.row(b,h,j,"SKIP");rt.paircheck(lane,a,b)
   assert q["exposed"]==rt.expose(a)
   if j["stratum"]=="conditional":assert q["exposed"]
   for move,g in q["tails"].items():rules.tail(g,h+[int(move)],j,actor,"SEQ")
   r=labelcheck(q)
   if r is not None:labels.append(r)
  else:assert j["stratum"]=="conditional"
  ct.update(devcounts(q))
 assert dict(ct)==lk["counts"]
 out=dict(lane=lane,counts=dict(ct),labels=labels,lock=sha(D/f"DEVLOCK108_{lane}.json"),request_history_alias_recovered=rules.alias_recovered,scope="Actual legal history, receipt and fixed continuation replay. Original generic metadata history alias reconstructed from separate immutable per-row history; wire request generated at call time, not captured verbatim.")
 write(D/f"DEVREVIEW108_{lane}.json",out);print("DEV_REVIEW",lane,dict(ct),flush=True)
def arena(lane):
 rules=Rules(lane);lk,gs=load(lane,"arena");models=read(D/"MODELS108.json");jobs={j["id"]:j for j in rt.plan(lane) if j["id"] in read(D/"ARENA_PLAN108.json")["lanes"][lane]};ct=C.Counter();data={};price=rt.PRICE[lane]
 for g in gs:
  j=g["job"];assert j==jobs[j["id"]]
  a=g["arm"];c=g["actor"];k=j["id"],a,c;assert k not in data
  rules.tail(g,rules.opening(j),j,c,a,models)
  ct.update(games=1,moves=len(g["rows"]),calls=g["own"]+g["opponent"],terminal=int(g["terminal"]),censored=int(not g["terminal"]))
  data[k]=g
 assert len(gs)==7*len(jobs) and dict(ct)==lk["counts"]
 def bounds(g):return [g["Y"],g["Y"]] if g["terminal"] else [-1,1]
 def netbounds(x,y):
  a,b=bounds(x),bounds(y);dc=x["own"]-y["own"]
  return [a[0]-b[1]-price*dc,a[1]-b[0]-price*dc]
 arms={};contrasts={};fam={}
 for arm in ("SEQ","SKIP","CTG"):
  rr=[g for k,g in data.items() if k[1]==arm];ys=[g["Y"] for g in rr if g["terminal"]];n=len(rr);assert n==2*len(jobs)
  own_moves=sum(sum(r["side"]==g["actor"] for r in g["rows"]) for g in rr)
  arm_info=dict(games=n,terminal=len(ys),W=sum(y==1 for y in ys),D=sum(y==0 for y in ys),L=sum(y==-1 for y in ys),score_bounds=[(sum(ys)+len(ys))/(2*n),(sum(ys)+len(ys)+2*(n-len(ys)))/(2*n)],calls_game=st.mean(g["own"] for g in rr),calls_move=sum(g["own"] for g in rr)/own_moves,cpu_ms_game=st.mean(sum(r["cpu_ns"] for r in g["rows"] if r["side"]==g["actor"]) for g in rr)/1e6,own_moves=own_moves,actual_skip_decisions=sum(r["chosen"]=="SKIP" for g in rr for r in g["rows"] if r["side"]==g["actor"]))
  arms[arm]=arm_info
  fs=[]
  for i in jobs:
   games=[g for k,g in data.items() if k[0]==i and k[1]==arm];assert len(games)==2
   mir=next(g for k,g in data.items() if k[0]==i and k[1]=="BASE")
   lo=st.mean(bounds(g)[0] for g in games);hi=st.mean(bounds(g)[1] for g in games)
   dc=st.mean(g["own"] for g in games)-(mir["own"]+mir["opponent"])/2
   fs.append(dict(family=jobs[i]["family"],net_bounds=[lo-price*dc,hi-price*dc],payoff_bounds=[lo,hi],calls_delta=dc))
  fam[arm]=fs
 for arm in ("SKIP","CTG"):
  pairs=[]
  for k,g in data.items():
   if k[1]!=arm:continue
   b=data[k[0],"SEQ",k[2]]
   same=g["history"]==b["history"]
   # Same observed path is an equality of recorded trajectories; censored latent payoff still bounded conservatively.
   pairs.append(dict(family=jobs[k[0]]["family"],actor=k[2],same=same,calls_delta=g["own"]-b["own"],net_bounds=netbounds(g,b),payoff_delta=g["Y"]-b["Y"] if g["terminal"] and b["terminal"] else None))
  assert len(pairs)==2*len(jobs)
  contrasts[arm]=dict(pairs=pairs,same_history=sum(p["same"] for p in pairs),calls_delta=sum(p["calls_delta"] for p in pairs),mean_bounds=[st.mean(p["net_bounds"][k] for p in pairs) for k in (0,1)])
  if models[lane]["config"] is None and arm=="CTG":
   assert all(p["same"] and p["calls_delta"]==0 for p in pairs)
 out=dict(lane=lane,counts=dict(ct),arms=arms,vs_mirror=fam,contrasts=contrasts,model=sha(D/"MODELS108.json"),scope="New opening families; two roles/arm, no pooled population claims. Go9 deterministic reduced late panel. Actual terminal/censor replay.")
 write(D/f"ARENAAUDIT108_{lane}.json",out);print("ARENA_AUDIT",lane,dict(ct),arms,[(a,z["same_history"],z["calls_delta"],z["mean_bounds"]) for a,z in contrasts.items()],flush=True)
if __name__=="__main__":{"dev":dev,"arena":arena}[sys.argv[1]](sys.argv[2])
