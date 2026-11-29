from pathlib import Path
import sys,json,random,itertools
D=Path(__file__).resolve().parent;ROOT=D.parents[2];P80=D.parent/'quartz_origin80_continuation_20261129';P79=D.parent/'quartz_origin79_support_20261129';P78=D.parent/'quartz_origin78_voc_20261129';P77=D.parent/'quartz_origin77_context_20261129';P76=D.parent/'quartz_origin76_evolve_20261129';T=ROOT.parent/'quartz_origin81_bayes_run_20261129'
sys.path.insert(0,str(P80))
from plan80 import read,sha,family,quiet
from data80 import rows
from fit80 import all_arms
def main():
 p=read(P80/'PLAN80.json');a=all_arms(p);xs=rows('TRAIN',P80);ids=[k for k in sorted(a) if k.startswith(('G','M','REVIVE_'))];out=[]
 for k in ids:
  q=[]
  for s in p['seeds']:
   for g in ('central','whole'):
    zz=[r['arms'][k] for r in xs if r['seed']==s and r['job']['geometry']==g];assert zz
    q.append(round(1e6*sum(x['delta'][0]-.01*x['extra'] for x in zz)/len(zz)))
  out.append([k,a[k]['genes'],q])
 raw=json.dumps(out,separators=(',',':'));(D/'GA_INPUT81.json').write_text(raw)
 ga=read(D/'GA81.json');assert sha(D/'GA_INPUT81.json')==ga['input_sha256'] and len(ids)==46
 assert sha(T/'mcts_demo')==p['binary_sha256']
 for m in p['models'].values():assert sha(m['path'])==m['sha256']
 arms=dict(a);assert len(arms)==51
 for c in ga['children']:arms[c['id']]=dict(genes=c['genes'],adaptive=True,mode='ORIGINAL',target=8)
 for f,r,t in itertools.product((0,1),repeat=3):
  genes=(['FISH'] if f else [])+['SUSC']+(['RESID'] if r else [])+(['RETAIN'] if t else [])
  arms[f'F{f}{r}{t}']=dict(genes=genes,adaptive=False,mode='ORIGINAL',target=8)
 assert len(arms)==65
 prior=set();locks={}
 for file in sorted(D.parent.glob('quartz_*/PLAN*.json')):
  if file.parent==D:continue
  j=read(file).get('jobs',[]);hs=[x['opening'] for x in j if isinstance(x,dict) and isinstance(x.get('opening'),list) and len(x['opening'])==4 and all(type(a)==int and 0<=a<49 for a in x['opening'])] if isinstance(j,list) else []
  if hs:prior.update(map(family,hs));locks[str(file.relative_to(ROOT))]=sha(file)
 n=len(prior);rng=random.Random(202611298100);jobs=[]
 for split,N in [('TRAIN',24),('CAL',12),('TEST',24),('ARENA',20)]:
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
 assert len(prior)==n+80
 refs=dict(p['refs']);refs.update({str(x.relative_to(ROOT)):sha(x) for x in [P80/'PLAN80.json',P80/'MODEL80.json',P80/'TRAIN_LOCK.json',P80/'CHILD_LOCK.json',P80/'collect80.py',P80/'policy80.py',P78/'collect78.py',P78/'policy78.py',P80/'audit80.py',D/'GA81.json',D/'GA_INPUT81.json']})
 z=dict(parent='3c751644a54a6d3de20e66feaf808028fdcb37ee',jobs=jobs,arms=arms,seeds=p['seeds'],models=p['models'],binary_sha256=p['binary_sha256'],prior_families=n,prior_locks=locks,refs=refs,workers=6,scan_max_ply=18,late_cut=8,continuation=['C0','U8'],prices=[0,.002,.005,.01,.02,.05,.1],ni_margin=.05,saving_min=.30,root_price=.5,bootstrap_seed=202611298101,bootstrap_reps=4000,prior_per_y=1,prior_cost=4,posterior_k=2)
 (D/'PLAN81.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('prior',n,'fresh',len(jobs),'arms',len(arms),'GA source',ga['input_sha256'])
if __name__=='__main__':main()
