from paths107 import *
import fit_neural100 as fit,live95 as old,data106
import random,collections,gzip
MASKS=[sum(1<<((y+i*dy)*7+x+i*dx) for i in range(4)) for y in range(7) for x in range(7) for dx,dy in ((1,0),(0,1),(1,1),(-1,1)) if 0<=x+3*dx<7 and 0<=y+3*dy<7]
def win(a):return any(a&m==m for m in MASKS)
def wins(a,b):
 return [m for m in range(49) if not (a|b)>>m&1 and win(a|1<<m)]
def hard(h):
 a=sum(1<<m for m in h[::2]);b=sum(1<<m for m in h[1::2]);a,b=(a,b) if len(h)%2==0 else (b,a)
 if wins(a,b) or wins(b,a):return False
 viable=0;threats=0
 for m in range(49):
  if (a|b)>>m&1:continue
  aa=a|1<<m
  if not wins(b,aa) and len(wins(aa,b))<2:viable+=1;threats+=len(wins(aa,b))==1
 return viable>=3 and threats>=2
def main():
 a,_=data106.load();fs={r["family"] for r in a};bs=set();src={}
 dev,prov=fit.data();fs.update(read(ORIG/"docs/research/quartz_origin100_divergent_20261201/TRAIN_FAMILIES100.json")["families"])
 def add(h):
  if isinstance(h,list) and len(h)>=4 and all(type(m) is int and 0<=m<49 for m in h) and len(set(h))==len(h):
   fs.add(fit.canonical(h));bs.add(tuple(old.family(h)))
 for r in a:add(r["h"])
 for r in dev:add(r["history"])
 for p in sorted(ORIG.glob("docs/research/quartz_*/PLAN*.json"))+sorted(ORIG.glob("docs/research/quartz_*/NN_PLAN*.json")):
  q=read(p)
  if not isinstance(q,dict):continue
  js=q.get("jobs",[]);js=[j for v in js.values() if isinstance(v,list) for j in v] if isinstance(js,dict) else js
  n=len(fs),len(bs)
  for j in (js if isinstance(js,list) else [])+q.get("nn",[]):
   if isinstance(j,dict):add(j.get("opening",j.get("history",j.get("h",[]))))
  if n!=(len(fs),len(bs)):src[str(p)]=sha(p)
 for p in (P103/"NN_LOCK103.json",P106/"NN_LOCK106.json"):
  for f in read(p)["files"]:
   assert sha(f["file"])==f["sha256"];src[f["file"]]=f["sha256"]
   for g in map(json.loads,gzip.open(f["file"],"rt")):
    add(g["job"]["opening"])
    for r in g["rows"]:add(r["history"])
 for kind in ("dev","arena"):
  for j in read(P106/"NNPLAN106.json")[kind]:add(j["history"])
 prior=len(fs);rng=random.Random(2026120110701);jobs=[];rejected=collections.Counter()
 # 32 developmental roots; extra independent arena families frozen now, no post-outcome selection.
 for i in range(40):
  tag="representative" if i<16 or 32<=i<36 else "hard"
  k=(4,6,8,10)[i%4] if tag=="representative" else (6,8,10,12)[i%4]
  for attempt in range(100000):
   h=rng.sample(range(49),k)
   if any(old.outcome(h[:j]) is not None for j in range(1,k+1)):rejected["terminal"]+=1;continue
   if tag=="hard" and not hard(h):rejected["hard_geometry"]+=1;continue
   f=fit.canonical(h);b=tuple(old.family(h))
   if f in fs or b in bs:rejected["known_family_or_board"]+=1;continue
   break
  else:raise RuntimeError(("generation exhausted",i))
  fs.add(f);bs.add(b);jobs.append(dict(id=i if i<32 else i-32,history=h,opening=h,family=f,seed=(41,101,211)[i%3],stratum=tag,split="DEV" if i<32 else "ARENA",color_order=rng.sample([-1,1],2)))
 assert len({j["family"] for j in jobs})==40
 write(D/"NNPLAN107.json",dict(dev=jobs[:32],arena=jobs[32:],models=read(P106/"NNPLAN106.json")["models"],prior_families=prior,rejects=dict(rejected),sources=src,hard_definition="no current immediate wins for either player, >=3 non-immediate-loss/non-fork-win replies and >=2 single-threat candidates",caps=[8,32,64],gate={"conditional_net":.02,"improved_payoff_contexts":2},scope="Frozen before evaluation; deterministic geometry stratum; no continuation outcomes. Eligibility is measured, not selected after outcomes."))
 print("NNPLAN107",prior,dict(rejected),flush=True)
if __name__=="__main__":main()
