from paths108 import *
from weights100 import proposal
import collections as C,statistics as st
LANES=("rapfi","go9","hex7_mohex")
def signal(vals):
 return dict(mean=st.mean(vals) if vals else 0.,families=len(vals),family_values=vals)
def interval(bounds):
 lo=st.mean(x[0] for x in bounds);hi=st.mean(x[1] for x in bounds)
 return dict(mean=lo if lo>0 else hi if hi<0 else 0.,families=len(bounds),family_bounds=bounds,mean_bounds=[lo,hi])
def put(w,eid,scope):
 assert eid not in {e["id"] for e in w["evidence"]}
 w["evidence"].append(dict(id=eid,credits={},before=w["masses"].copy(),after=w["masses"].copy(),scope=scope))
 w["origin108_updates"].append(eid)
def dev():
 w=read(D/"MATHHARNESS108.json");assert w["history"][-1]["stage"]=="108:C05";data=read(RUN/"FIT_OOF108.json");a=read(D/"DEV_AUDIT108.json")
 slots=read(D/"MUTATIONS108.json")["draws"];cfgs=read(D/"MUTATIONS108.json")["configs"]
 def key(z):return f'{z["mode"]}:{z["risk"]}:{z["shrink"]}'
 c=C.Counter(key(x) for x in slots if "mode" in x)
 pri={"SEQ":1.,**{key(z):float(max(1,c[key(z)])) for z in cfgs}}
 out={}
 for lane,z in data.items():
  eid="108:dev:"+lane+":"+sha(D/f"DEVLOCK108_{lane}.json")
  sig={"SEQ":signal([0.]*a["lanes"][lane]["fit_rows"])}
  for r in z["results"]:sig[key(r["config"])]=signal([x["realized"] for x in r["ctg"]["rows"]])
  out[lane]=proposal(pri,sig,eid);out[lane]["selected_config"]=a["lanes"][lane]["config"]
  put(w,eid,"New fixed-tail developmental interventions only; no global strength credit.")
 w["ctg108_development"]=out;write(D/"MATHHARNESS108.json",w);write(D/"DEV_WEIGHT108.json",dict(lanes=out,bank=w["bank"],scope="Actual single-intervention family OOF proposal; not arena performance."))
 print("DEV_WEIGHTS",[(k,v["selected_config"]) for k,v in out.items()],flush=True)
def fresh():
 w=read(D/"MATHHARNESS108.json");assert w["history"][-1]["stage"]=="108:C06"
 models=read(D/"MODELS108.json");out={}
 for lane in LANES:
  a=read(D/f"ARENAAUDIT108_{lane}.json");eid="108:fresh:"+lane+":"+sha(D/f"ARENALOCK108_{lane}.json")
  if lane=="rapfi":
   prior=w["rapfi107_proposal"]["lanes"][lane]["masses"];pr={"BASE":prior["B128"],"SEQ":prior["SEQ64"],"SKIP":prior["SKIP64"]}
  else:
   prior=w["multigame107_proposal"]["lanes"][lane]["masses"];pr={"BASE":prior["B32"],"SEQ":prior["ADAPT_SEQ"],"SKIP":prior["ADAPT_FULL"]}
  n=len(a["vs_mirror"]["SEQ"]);sig={"BASE":signal([0.]*n)}
  for arm in ("SEQ","SKIP"):sig[arm]=interval([x["net_bounds"] for x in a["vs_mirror"][arm]])
  if models[lane]["config"] is not None:
   pr["CTG"]=(pr["SEQ"]+pr["SKIP"])/2
   sig["CTG"]=interval([x["net_bounds"] for x in a["vs_mirror"]["CTG"]])
  p=proposal(pr,sig,eid);p["alias"]={"CTG":"SEQ"} if models[lane]["config"] is None else {}
  p["scope"]="Fresh lane-specific proposal, same evaluator; no pooled operator attribution; CTG fallback alias not credited separately."
  for arm in ("SKIP","CTG"):
   groups=C.defaultdict(list)
   for z in a["contrasts"][arm]["pairs"]:groups[z["family"]].append(z["net_bounds"])
   p[arm+"_vs_SEQ"]=interval([[st.mean(x[k] for x in b) for k in (0,1)] for b in groups.values()])
  out[lane]=p;put(w,eid,"Fresh matched opening-family arena evidence once per lane; no pooled global gene credit.")
 w["ctg108_fresh"]=out;write(D/"MATHHARNESS108.json",w);write(D/"FRESH_WEIGHT108.json",dict(lanes=out,bank=w["bank"],scope="Lane-specific next proposal; not probability of optimal play."))
 print("FRESH_WEIGHTS",[(k,v["probabilities"]) for k,v in out.items()],flush=True)
if __name__=="__main__":globals()[sys.argv[1]]()
