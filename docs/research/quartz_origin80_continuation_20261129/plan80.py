from pathlib import Path
import sys,json,random
D=Path(__file__).resolve().parent;ROOT=D.parents[2];P79=D.parent/'quartz_origin79_support_20261129';P78=D.parent/'quartz_origin78_voc_20261129';P77=D.parent/'quartz_origin77_context_20261129';P76=D.parent/'quartz_origin76_evolve_20261129';T=ROOT.parent/'quartz_origin80_continuation_run_20261129'
sys.path.insert(0,str(P79))
from plan79 import read,sha,family,quiet
def main():
 p=read(P79/'PLAN79.json');assert sha(T/'mcts_demo')==p['binary_sha256']
 for m in p['models'].values():assert sha(m['path'])==m['sha256']
 prior=set();locks={}
 for file in sorted(D.parent.glob('quartz_*/PLAN*.json')):
  if file.parent==D:continue
  j=read(file).get('jobs',[]);hs=[x['opening'] for x in j if isinstance(x,dict) and isinstance(x.get('opening'),list) and len(x['opening'])==4 and all(type(a)==int and 0<=a<49 for a in x['opening'])] if isinstance(j,list) else []
  if hs:prior.update(map(family,hs));locks[str(file.relative_to(ROOT))]=sha(file)
 n=len(prior);rng=random.Random(202611298000);jobs=[]
 for split,N in [('TRAIN',64),('CAL',32),('TEST',48),('ARENA',24)]:
  strata=[(g,phase) for g in ('central','whole') for phase in (('natural',) if split=='ARENA' else ('natural','quiet8'))]
  for geo,phase in strata:
   cells=[7*r+c for r in range(1,6) for c in range(1,6)] if geo=='central' else list(range(49))
   for _ in range(N//len(strata)):
    while True:
     h=rng.sample(cells,4);f=family(h)
     if f in prior:continue
     start=quiet(h,rng,8) if phase=='quiet8' else h.copy()
     if start is None:continue
     break
    prior.add(f);jobs.append(dict(id=len(jobs),opening=h,start=start,family=f,geometry=geo,phase=phase,split=split,color_order=rng.sample([1,-1],2)))
 assert len(prior)==n+168
 refs=dict(p['refs']);refs.update({str(x.relative_to(ROOT)):sha(x) for x in [P79/'PLAN79.json',P79/'MODEL79.json',P79/'TRAIN_LOCK.json',P78/'collect78.py',P78/'policy78.py',P79/'audit79.py',P79/'rapfi79.py']})
 z=dict(parent='36459de367ef96501ef943f7d3a3bc513972489d',jobs=jobs,arms=p['arms'],seeds=p['seeds'],models=p['models'],binary_sha256=p['binary_sha256'],prior_families=n,prior_locks=locks,refs=refs,workers=6,scan_max_ply=18,late_cut=8,continuation=['C0','U8'],shrinkage=8,tail_shrinkage=2,tail_eta=.5,prices=[0,.005,.01,.02,.05,.1,.2],ni_margin=.05,saving_min=.30,root_price=.5,bootstrap_seed=202611298001,bootstrap_reps=4000,ga_seed=2026112980,ga_children=6)
 (D/'PLAN80.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
 print('prior',n,'fresh',len(jobs),'parent arms',len(p['arms']),'jobs',[(sp,sum(j['split']==sp for j in jobs)) for sp in ('TRAIN','CAL','TEST','ARENA')])
if __name__=='__main__':main()
