from paths98 import *
import random
import live95
from paths94 import family
def main():
 p,m,r=live95.load();nn=set();rap=set();locks={}
 for f in sorted(D.parent.glob('quartz_*/PLAN*.json'))+sorted(D.parent.glob('quartz_*/RAPFI_PLAN*.json'))+sorted(D.parent.glob('quartz_*/A1_PLAN*.json'))+sorted(D.parent.glob('quartz_*/HISTORY_PLAN*.json')):
  if f.parent==D:continue
  z=read(f);js=z.get('jobs',[]);js=js if isinstance(js,list) else [v for a in js.values() if isinstance(a,list) for v in a] if isinstance(js,dict) else []
  js=js+z.get('nn',[])+z.get('rapfi',[]) if isinstance(z.get('nn',[]),list) and isinstance(z.get('rapfi',[]),list) else js
  n=len(nn)+len(rap)
  for j in js:
   if not isinstance(j,dict):continue
   h=j.get('opening',[])
   if len(h)==4 and all(type(a)==int and 0<=a<49 for a in h):nn.add(tuple(family(h)))
   if len(h)==6 and all(type(a)==int and 0<=a<225 for a in h) and isinstance(j.get('family'),str):rap.add(live95.rf.e.family(h))
  if n!=len(nn)+len(rap):locks[str(f.relative_to(ROOT))]=sha(f)
 rap.update(live95.rf.e.historical()[0])
 rng=random.Random(202611309801);n0=len(nn);r0=len(rap);a=[];b=[]
 for i in range(48):
  cells=[7*r+c for r in range(1,6) for c in range(1,6)] if i%2==0 else list(range(49))
  while True:
   h=rng.sample(cells,4);f=tuple(family(h))
   if f not in nn:break
  nn.add(f);a.append(dict(id=i,opening=h,family=list(f),color_order=rng.sample([1,-1],2),geometry='central' if i%2==0 else 'whole',split='DEV' if i<24 else 'ARENA'))
 for i in range(28):
  while True:
   x,y=rng.randrange(4,11),rng.randrange(4,11);h=rng.sample([15*r+c for r in range(x-2,x+3) for c in range(y-2,y+3)],6);f=live95.rf.e.family(h)
   if f not in rap:break
  rap.add(f);b.append(dict(id=i,opening=h,family=f,seed=rng.randrange(2**63),color_order=rng.sample([1,-1],2),split='DEV' if i<12 else 'ARENA'))
 dump(D/'PLAN98.json',dict(nn=a,rapfi=b,models=p['models'],nn_reference_binary=p['nn_binary'],rapfi_binary=p['rapfi_binary'],rapfi_assets=p['rapfi_assets'],prior_nn=n0,prior_rapfi=r0,prior_locks=locks,parent_plan=sha(P97/'PLAN97.json'),parent_native=sha(P97/'BINARY97.json'),parent_weights=sha(P97/'MATHHARNESS97.json'),parent_model=sha(P95/'MODEL95.json'),parent_ablations=sha(P95/'ABLATIONS95.json'),price_nn=.01,price_rapfi=.002,nn_arms=['COMPACT_GEOM','SAFE_PRIOR0','M3_NATIVE','MUT1','C0','C1','C2','C3'],rapfi_arms=['Q64','Q96','H97','TARGET_ALWAYS','TARGET_LEARN'],time_price=.002,rap_scan_max=32,rap_admit_high=.75,rap_admit_low=.25,scope='fresh families, paired sides, inherited evaluator identity; no A1 promotion, native/reference match before timing'))
 print('PLAN',n0,r0,len(a),len(b),sha(D/'PLAN98.json'))
if __name__=='__main__':main()
