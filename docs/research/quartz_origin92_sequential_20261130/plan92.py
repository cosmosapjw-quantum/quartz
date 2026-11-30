from paths92 import *
import json,random
def main():
 p=read(P91/'PLAN91.json');b=ROOT.parent/'quartz_origin91_teacher_run_20261130'
 assert sha(b/'mcts_demo')==read(P91/'BINARY91.json')['binary']
 for m in p['models'].values():assert sha(m['path'])==m['sha256']
 (T/'mcts_frozen91').symlink_to(b/'mcts_demo')
 (T/'mcts_demo').symlink_to(b/'mcts_demo') # collection identity only; native build copied to distinct path
 for n in ('libreadout84.so','mcts_rapfi88'):(T/n).symlink_to(b/n)
 prior=set();locks={}
 for f in sorted(D.parent.glob('quartz_*/PLAN*.json'))+sorted(D.parent.glob('quartz_*/HISTORY_PLAN*.json'))+sorted(D.parent.glob('quartz_*/A1_PLAN*.json')):
  if f.parent==D:continue
  js=read(f).get('jobs',[])
  if not isinstance(js,list):continue
  hs=[j['opening'] for j in js if isinstance(j,dict) and isinstance(j.get('opening'),list) and len(j['opening'])==4 and all(type(a)==int and 0<=a<49 for a in j['opening'])]
  if hs:prior.update(map(family,hs));locks[str(f.relative_to(ROOT))]=sha(f)
 n=len(prior);rng=random.Random(202611309200);jobs=[]
 for split,N in [('TRAIN',16),('CAL',12),('TEST',12),('ARENA',64)]:
  for geo in ('central','whole'):
   cells=[7*r+c for r in range(1,6) for c in range(1,6)] if geo=='central' else list(range(49))
   for _ in range(N//2):
    while True:
     h=rng.sample(cells,4);f=family(h)
     if f not in prior:break
    prior.add(f);jobs.append(dict(id=len(jobs),opening=h,family=f,geometry=geo,split=split,color_order=rng.sample([1,-1],2)))
 hist=[dict(j,split='HIST') for j in p['jobs'] if j['split']=='ARENA']
 refs={str(f.relative_to(ROOT)):sha(f) for f in [P91/'PLAN91.json',P91/'MODEL91.json',P91/'CANDIDATES91.json',P91/'BINARY91.json',P91/'GA91.json',P91/'AUDIT91.json',P91/'HIST_LOCK.json',P91/'TRAIN_LOCK.json',P91/'TEST_LOCK.json',P91/'ARENA_LOCK.json',P91/'common91.py',P91/'bridge91.py',P91/'policy91.py',P89/'MODEL89.json',P87/'MODEL87.json',P89/'ga_ops89.py']}
 z=dict(parent='93e8ab05879219661aed4e73953cd3e3fc7a7dd5',jobs=jobs,hist_jobs=hist,prior_families=n,prior_locks=locks,refs=refs,seeds=p['seeds'],models=p['models'],workers=6,price=.01,bootstrap_reps=4000,bootstrap_seed=202611309201,ni_margin=.05,saving_min=.3,frozen_binary=sha(T/'mcts_frozen91'),continuations=['GEOM','FULL_G'],development='old91 retained HIST/TRAIN/TEST, old91 ARENA trajectory relabel, fresh TRAIN G/T/PROBE1 occupancy; old all reclassified development',cal_rule='complete-game family mean net, score>=GEOM, strict positive improvement over best score-eligible reference; no holdout selection')
 (D/'PLAN92.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
 print('FRESH',len(jobs),'HIST',len(hist),'PRIOR',n)
if __name__=='__main__':main()
