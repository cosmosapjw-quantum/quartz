"""Family-disjoint validation of one-step intervention advantage, not whole-game counterfactual."""
from paths108 import *
import ctg108,collections as C,statistics as st,gzip,math
LANES=("rapfi","go9","hex7_mohex");PRICE={"rapfi":.002,"go9":.01,"hex7_mohex":.01}
def labelcheck(q):
 if not q["selected"]:return None
 a,b=q["seq"],q["skip"];assert a==q["scan"][-1]
 x=q["tails"][str(a["move"])];y=q["tails"][str(b["move"])]
 assert len(q["tails"])==1+int(a["move"]!=b["move"])
 for t in q["tails"].values():
  assert t["own"]==sum(r["calls"] for r in t["rows"] if r["side"]==q["actor"])
  assert t["opponent"]==sum(r["calls"] for r in t["rows"] if r["side"]!=q["actor"])
 if not(x["terminal"] and y["terminal"]):assert q["label"] is None;return None
 r=dict(family=q["job"]["family"],stratum=q["job"]["stratum"],cell=a["context"]["cell"],progress=a["context"]["progress"],Y=y["Y"]-x["Y"],local=b["calls"]-a["calls"],tail=y["own"]-x["own"],exposed=q["exposed"],changed=a["move"]!=b["move"])
 assert r==q["label"]
 if not r["changed"]:assert r["Y"]==r["tail"]==0
 return r
def value(r,price):return r["Y"]-price*(r["local"]+r["tail"])
def evaluate(rows,cfg,price,local=False):
 out=[]
 for r in rows:
  train=[z for z in rows if z["family"]!=r["family"]]
  p=ctg108.predict(train,cfg,dict(cell=r["cell"],progress=r["progress"]),price,local=local)
  x=value(r,price);out.append(dict(family=r["family"],stratum=r["stratum"],actual=x,pred=p["mean"],score=p["score"],support=p["support"],skip=p["skip"],realized=x*int(p["skip"]),payoff=r["Y"]*int(p["skip"]),local=r["local"]*int(p["skip"]),tail=r["tail"]*int(p["skip"])))
 n=len(out);den=max(1,n);return dict(mean=sum(r["realized"] for r in out)/den,positive=sum(r["realized"]>1e-12 for r in out),negative=sum(r["realized"]< -1e-12 for r in out),skips=sum(r["skip"] for r in out),payoff=sum(r["payoff"] for r in out)/den,mse=sum((r["pred"]-r["actual"])**2 for r in out)/den,rows=out)
def main():
 configs=read(D/"MUTATIONS108.json")["configs"];models={};audit={};oof={}
 for lane in LANES:
  lk=read(D/f"DEVLOCK108_{lane}.json");assert sha(lk["file"])==lk["sha256"] and lk["freeze"]==sha(D/"DEV_FREEZE108.json")
  qs=[json.loads(l) for l in gzip.open(lk["file"],"rt")];assert len(qs)==8 and len({q["job"]["family"] for q in qs})==8
  labels=[r for q in qs if (r:=labelcheck(q)) is not None];price=PRICE[lane];assert len(labels)==lk["counts"]["complete"]
  # Fit only complete single interventions. All rows, including proof bypass, represent the chosen panel; conditional nonexposure retained separately.
  rows=[r for r in labels if r["cell"]>=0]
  results=[]
  for i,cfg in enumerate(configs):
   z=evaluate(rows,cfg,price);loc=evaluate(rows,cfg,price,local=True)
   results.append(dict(id=i,config=cfg,ctg=z,local=loc))
  # Nested outer family hold-out: select inside outer training only, evaluate outer row, not same data used for model selection.
  nested=[]
  for r in rows:
   tr=[z for z in rows if z["family"]!=r["family"]]
   cand=[]
   for i,cfg in enumerate(configs):
    z=evaluate(tr,cfg,price)
    if z["mean"]>1e-12 and z["positive"]>=2:cand.append((z["mean"],-i,cfg))
   c=max(cand,key=lambda t:(t[0],t[1]))[2] if cand else None
   p=ctg108.predict(tr,c,dict(cell=r["cell"],progress=r["progress"]),price)
   nested.append(dict(family=r["family"],config=c,skip=p["skip"],actual=value(r,price),net=value(r,price)*int(p["skip"]),payoff=r["Y"]*int(p["skip"])))
  n=len(rows);den=max(1,n)
  nested_mean=sum(r["net"] for r in nested)/den;positives=sum(r["net"]>1e-12 for r in nested)
  candidates=[z for z in results if z["ctg"]["mean"]>1e-12 and z["ctg"]["positive"]>=2]
  best=max(candidates,key=lambda z:(z["ctg"]["mean"],-z["id"])) if candidates else None
  admit=best is not None and nested_mean>1e-12 and positives>=2
  cfg=best["config"] if admit else None
  models[lane]=dict(rows=rows,config=cfg,price=price,scope="Fixed one-intervention predictor; selected using development only; no prospective refit.")
  local_best=max(results,key=lambda z:(z["local"]["mean"],-z["id"])) if results else None
  def summar(rs):
   return dict(n=len(rs),Y=sum(r["Y"] for r in rs),local=sum(r["local"] for r in rs),tail=sum(r["tail"] for r in rs),changed=sum(r["changed"] for r in rs),positive=sum(value(r,price)>1e-12 for r in rs),negative=sum(value(r,price)<-1e-12 for r in rs),net=sum(value(r,price) for r in rs),oracle=sum(max(0,value(r,price)) for r in rs))
  strata={}
  for name in ("representative","conditional"):
   sub=[q for q in qs if q["job"]["stratum"]==name];rs=[r for r in labels if r["stratum"]==name]
   strata[name]=dict(families=len(sub),selected=sum(q["selected"] for q in sub),exposed=sum(q.get("exposed",False) for q in sub),complete=len(rs),**{k:v for k,v in summar(rs).items() if k!="n"})
  audit[lane]=dict(counts=lk["counts"],labels=summar(labels),fit_rows=n,strata=strata,fit_gate=admit,config=cfg,nested=dict(mean=nested_mean,positive=positives,negative=sum(r["net"]< -1e-12 for r in nested),skips=sum(r["skip"] for r in nested),payoff=sum(r["payoff"] for r in nested)/den),best_oof={k:v for k,v in best["ctg"].items() if k!="rows"} if best else None,best_local={k:v for k,v in local_best["local"].items() if k!="rows"} if local_best else None,sensitivity={str(p):evaluate(rows,cfg,p)["mean"] for p in (price/2,price,price*2)} if cfg else {})
  oof[lane]=dict(results=results,nested=nested,labels=labels)
  print(lane,audit[lane],flush=True)
 write(D/"MODELS108.json",models);write(D/"DEV_AUDIT108.json",dict(lanes=audit,scope="Complete fixed-tail paired development labels; nested family holdout; no independent arena strength. Conditional stratum enriched; do not pool into population rate."))
 write(RUN/"FIT_OOF108.json",oof)
if __name__=="__main__":main()
