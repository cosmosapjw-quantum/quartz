from paths94 import *
import json,random

def main():
 p=read(P93/'PLAN93.json')
 for m in p['models'].values():assert sha(Path(m['path']))==m['sha256']
 target=T93/'mcts_native93';assert sha(target)==read(P93/'BINARY93.json')['binary']
 (T/'mcts_frozen93').symlink_to(target)
 prior=set();locks={}
 for f in sorted(D.parent.glob('quartz_*/PLAN*.json'))+sorted(D.parent.glob('quartz_*/HISTORY_PLAN*.json'))+sorted(D.parent.glob('quartz_*/A1_PLAN*.json')):
  if f.parent==D:continue
  js=read(f).get('jobs',[])
  if not isinstance(js,list):continue
  hs=[j['opening'] for j in js if isinstance(j,dict) and isinstance(j.get('opening'),list) and len(j['opening'])==4 and all(type(a)==int and 0<=a<49 for a in j['opening'])]
  if hs:prior.update(map(family,hs));locks[str(f.relative_to(ROOT))]=sha(f)
 n=len(prior);rng=random.Random(202611309400);jobs=[]
 for sp,N in [('TRAIN',16),('CAL',12),('ARENA',48)]:
  for geo in ('central','whole'):
   cells=[7*r+c for r in range(1,6) for c in range(1,6)] if geo=='central' else list(range(49))
   for _ in range(N//2):
    while True:
     h=rng.sample(cells,4);f=family(h)
     if f not in prior:break
    prior.add(f);jobs.append(dict(id=len(jobs),opening=h,family=f,geometry=geo,split=sp,color_order=rng.sample([1,-1],2)))
 refs={str(f.relative_to(ROOT)):sha(f) for f in [P93/'PLAN93.json',P93/'CANDIDATES93.json',P93/'MODEL93.json',P93/'BINARY93.json',P93/'ARENA_LOCK.json',P93/'HIST_LOCK.json',P93/'TRAIN_LOCK.json',P93/'runtime93.py',P93/'policy93.py',P92/'CANDIDATES92.json',P92/'policy92.py',P89/'ga_ops89.py',D/'input/QUARTZ_THEORY_CONTRACTS.json']}
 z=dict(parent='b88f087ec5c432013ddb5bfbf316dea31a96ed14',jobs=jobs,prior_families=n,prior_locks=locks,refs=refs,seeds=p['seeds'],models=p['models'],workers=3,price=.01,bootstrap_reps=4000,bootstrap_seed=202611309401,frozen_binary=sha(target),source_arms=['SX1','SX2','S04'],continuations=['GEOM'],controls=['COMPACT_GEOM','KX5','SX2','NORETAIN','R05'],cal_rule='candidate score >= GEOM and SX2, strict net improvement over both; else GEOM',scope='fixed SX2 acquisition, conditional readout, same checkpoint B32, 7x7 K4; old ARENA demoted to development; fresh natural holdout')
 (D/'PLAN94.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('FRESH94',len(jobs),'PRIOR',n,flush=True)
if __name__=='__main__':main()
