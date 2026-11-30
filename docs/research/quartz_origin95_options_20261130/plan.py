from paths95 import *
import random
import rapfi94 as rf
def main():
 RUN.mkdir(exist_ok=False)
 p=read(P94/'PLAN94.json');r=rf.setup()
 assert sha(NATIVE)==p['frozen_binary']
 for m in p['models'].values():assert sha(m['path'])==m['sha256']
 used=set();usedR=set(rf.e.historical()[0]);locks={}
 def jobs(z):
  v=z.get('jobs',[])
  if isinstance(v,list):return v
  if isinstance(v,dict):return [j for a in v.values() if isinstance(a,list) for j in a]
  return []
 for f in sorted(D.parent.glob('quartz_*/PLAN*.json'))+sorted(D.parent.glob('quartz_*/RAPFI_PLAN*.json'))+sorted(D.parent.glob('quartz_*/HISTORY_PLAN*.json'))+sorted(D.parent.glob('quartz_*/A1_PLAN*.json')):
  if f.parent==D:continue
  z=read(f);n=len(used)+len(usedR)
  for j in jobs(z):
   if not isinstance(j,dict):continue
   h=j.get('opening',[]);ff=j.get('family')
   if len(h)==4 and all(type(x)==int and 0<=x<49 for x in h):used.add(tuple(family(h)))
   if isinstance(ff,str) and len(h)==6 and all(type(x)==int and 0<=x<225 for x in h):usedR.add(rf.e.family(h))
  if n!=len(used)+len(usedR):locks[str(f.relative_to(ROOT))]=sha(f)
 rng=random.Random(202611309501);n0=len(used);r0=len(usedR);nn=[];rap=[]
 for i in range(24):
  cells=[7*a+b for a in range(1,6) for b in range(1,6)] if i%2==0 else list(range(49))
  while True:
   h=rng.sample(cells,4);f=tuple(family(h))
   if f not in used:break
  used.add(f);nn.append(dict(id=i,opening=h,family=list(f),geometry='central' if i%2==0 else 'whole',color_order=rng.sample([1,-1],2)))
 for i in range(12):
  while True:
   a,b=rng.randrange(4,11),rng.randrange(4,11);h=rng.sample([15*x+y for x in range(a-2,a+3) for y in range(b-2,b+3)],6);f=rf.e.family(h)
   if f not in usedR:break
  usedR.add(f);rap.append(dict(id=i,opening=h,family=f,seed=rng.randrange(2**63),color_order=rng.sample([1,-1],2)))
 dump(D/'PLAN95.json',dict(nn=nn,rapfi=rap,models={k:dict(path=v['path'],sha256=v['sha256']) for k,v in p['models'].items()},nn_binary=p['frozen_binary'],rapfi_binary=r['binary_sha256'],rapfi_assets=r['assets'],prior_nn=n0,prior_rapfi=r0,prior_locks=locks,price_nn=.01,price_rapfi=.002,seed=202611309501,nn_arms=['B32','COMPACT_GEOM','SAFE_PRIOR0','OPTIONS'],rapfi_arms=['B128','Q64','Q96','OPTIONS'],scope='fresh opening-family holdout, not P2 A1. historical R92 fully observed prefix labels development; ADV94 diagnostic only; candidate selection before arena'))
 print('FROZEN',n0,r0,len(nn),len(rap),sha(D/'PLAN95.json'))
if __name__=='__main__':main()
