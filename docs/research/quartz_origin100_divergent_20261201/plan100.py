from paths100 import *
import live95,random,gzip,subprocess
from paths94 import family
def main():
 p,m,r=live95.load();nn=set();rap=set();locks={}
 for f in sorted(D.parent.glob('quartz_*/PLAN*.json'))+sorted(D.parent.glob('quartz_*/RAPFI_PLAN*.json'))+sorted(D.parent.glob('quartz_*/A1_PLAN*.json'))+sorted(D.parent.glob('quartz_*/HISTORY_PLAN*.json')):
  if f.parent==D:continue
  z=read(f);js=z.get('jobs',[])
  js=js if isinstance(js,list) else [v for a in js.values() if isinstance(a,list) for v in a] if isinstance(js,dict) else []
  js=js+z.get('nn',[])+z.get('rapfi',[]) if isinstance(z.get('nn',[]),list) and isinstance(z.get('rapfi',[]),list) else js
  before=len(nn)+len(rap)
  for j in js:
   if not isinstance(j,dict):continue
   h=j.get('opening',[])
   if len(h)==4 and all(type(a)==int and 0<=a<49 for a in h):nn.add(tuple(family(h)))
   if len(h)==6 and all(type(a)==int and 0<=a<225 for a in h) and isinstance(j.get('family'),str):rap.add(live95.rf.e.family(h))
  if before!=len(nn)+len(rap):locks[str(f.relative_to(ROOT))]=sha(f)
 rap.update(live95.rf.e.historical()[0])
 rng=random.Random(2026120110001);n0,r0=len(nn),len(rap);a=[];b=[]
 for i in range(12):
  cells=[7*r+c for r in range(1,6) for c in range(1,6)] if i%2==0 else list(range(49))
  while True:
   h=rng.sample(cells,4);f=tuple(family(h))
   if f not in nn:break
  nn.add(f);a.append(dict(id=i,opening=h,family=list(f),color_order=rng.sample([1,-1],2),geometry='central' if i%2==0 else 'whole',split='ARENA'))
 for i in range(12):
  while True:
   x,y=rng.randrange(4,11),rng.randrange(4,11);h=rng.sample([15*r+c for r in range(x-2,x+3) for c in range(y-2,y+3)],6);f=live95.rf.e.family(h)
   if f not in rap:break
  rap.add(f);b.append(dict(id=i,opening=h,family=f,seed=rng.randrange(2**63),color_order=rng.sample([1,-1],2),split='ARENA'))
 out=dict(nn=a,rapfi=b,models=p['models'],nn_reference_binary=p['nn_binary'],rapfi_binary=p['rapfi_binary'],rapfi_assets=p['rapfi_assets'],
  prior_nn=n0,prior_rapfi=r0,prior_locks=locks,parent_plan=sha(P99/'PLAN99.json'),parent_weights=sha(P99/'MATHHARNESS99.json'),
  price_nn=.01,price_rapfi=.002,nn_arms=['COMPACT_GEOM','SAFE_PRIOR0','PAID_PRIOR','PC_ADD','PC_JOINT'],
  rapfi_arms=['Q64','GUARD99','D50','D100','BROAD4'],workers=3,
  scope='12 new opening families each, mirrored roles,3 frozen NN checkpoints; same evaluator per pair; family grouped inference; original P2 unchanged')
 assert not (D/'PLAN100.json').exists();write(D/'PLAN100.json',out)
 write(D/'BASELINE100.json',dict(parent=BASE,tree=subprocess.check_output(['git','rev-parse',BASE+'^{tree}'],text=True).strip(),
  current_branch=BR,models=p['models'],rapfi_assets=p['rapfi_assets'],reference_binaries={str(live95.NATIVE):sha(live95.NATIVE),str(ROOT.parent/'quartz_origin99_resident_run_20261130/mcts_native99'):sha(ROOT.parent/'quartz_origin99_resident_run_20261130/mcts_native99'),str(ROOT.parent/'quartz_origin99_resident_run_20261130/quartz_multigame_resident99'):sha(ROOT.parent/'quartz_origin99_resident_run_20261130/quartz_multigame_resident99')},
  source_before={f:sha(ROOT/f) for f in ['src/mcts/four_axis.rs','src/mcts_server/rapfi_k36.rs','src/bin/quartz_multigame_decomp.rs']},
  protected=['default.log','old research evidence','existing default search behavior','MQFT closed DAG']))
 print('PLAN100',len(a),len(b),'historical',n0,r0,sha(D/'PLAN100.json'))
if __name__=='__main__':main()
