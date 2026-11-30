from paths93 import *
import json,random
def main():
 p=read(P92/'PLAN92.json');b=ROOT.parent/'quartz_origin92_sequential_run_20261130'
 assert sha(b/'mcts_native92')==read(P92/'BINARY92.json')['binary']
 for m in p['models'].values():assert sha(m['path'])==m['sha256']
 (T/'mcts_frozen92').symlink_to(b/'mcts_native92')
 for n in ('libreadout84.so','mcts_rapfi88'):(T/n).symlink_to(b/n)
 prior=set();locks={}
 for f in sorted(D.parent.glob('quartz_*/PLAN*.json'))+sorted(D.parent.glob('quartz_*/HISTORY_PLAN*.json'))+sorted(D.parent.glob('quartz_*/A1_PLAN*.json')):
  if f.parent==D:continue
  js=read(f).get('jobs',[])
  if not isinstance(js,list):continue
  hs=[j['opening'] for j in js if isinstance(j,dict) and isinstance(j.get('opening'),list) and len(j['opening'])==4 and all(type(a)==int and 0<=a<49 for a in j['opening'])]
  if hs:prior.update(map(family,hs));locks[str(f.relative_to(ROOT))]=sha(f)
 n=len(prior);rng=random.Random(202611309300);jobs=[]
 for split,N in [('TRAIN',16),('CAL',12),('TEST',12),('ARENA',48)]:
  for geo in ('central','whole'):
   cells=[7*r+c for r in range(1,6) for c in range(1,6)] if geo=='central' else list(range(49))
   for _ in range(N//2):
    while True:
     h=rng.sample(cells,4);f=family(h)
     if f not in prior:break
    prior.add(f);jobs.append(dict(id=len(jobs),opening=h,family=f,geometry=geo,split=split,color_order=rng.sample([1,-1],2)))
 refs={str(f.relative_to(ROOT)):sha(f) for f in [P92/'PLAN92.json',P92/'CANDIDATES92.json',P92/'MODEL92.json',P92/'BINARY92.json',P92/'ARENA_LOCK.json',P92/'RETAINED_LOCK.json',P92/'HIST_LOCK.json',P92/'TRAIN_LOCK.json',P92/'TEST_LOCK.json',P92/'policy92.py',P92/'common92.py',P92/'bridge92.py',P89/'ga_ops89.py',P87/'MODEL87.json']}
 z=dict(parent='6142f43af1b7fa983c7aef98ba708223e698017d',jobs=jobs,prior_families=n,prior_locks=locks,refs=refs,seeds=p['seeds'],models=p['models'],workers=3,price=.01,bootstrap_reps=4000,bootstrap_seed=202611309301,frozen_binary=sha(T/'mcts_frozen92'),source_arms=['SX1','SX2','S04'],continuations=['GEOM','FULL_G'],cal_rule='score >= GEOM AND SX2 and strict priced improvement vs both GEOM and SX2; choose learned only, else GEOM',scope='same checkpoint B32 7x7 K4; fixed SX2 acquisition for new readout variants; old stage corpus prior, old arena actual occupied stops plus fresh TRAIN. Prior all development. Holdout TEST and ARENA after CAL freeze.')
 (D/'PLAN93.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('FRESH',len(jobs),'PRIOR',n)
if __name__=='__main__':main()
