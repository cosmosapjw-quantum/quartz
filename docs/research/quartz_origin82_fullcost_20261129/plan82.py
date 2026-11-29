from paths82 import D,ROOT,P81,P80,P78,T,read,sha,family,quiet
import random,json
def main():
 p=read(P81/'PLAN81.json');g=read(D/'GA82.json');arms=dict(p['arms']);assert len(arms)==65
 for c in g['children']:arms[c['id']]=dict(genes=c['genes'],adaptive=True,mode='ORIGINAL',target=8)
 for a in ('P_Q','P_VOTE','P_PRIOR','P_CHALL'):
  arms[a]=dict(genes=[],adaptive=False,mode='ORIGINAL',target=4)
 assert len(arms)==75
 prior=set();locks={}
 for file in sorted(D.parent.glob('quartz_*/PLAN*.json')):
  if file.parent==D:continue
  js=read(file).get('jobs',[]);hs=[x['opening'] for x in js if isinstance(x,dict) and isinstance(x.get('opening'),list) and len(x['opening'])==4 and all(type(a)==int and 0<=a<49 for a in x['opening'])] if isinstance(js,list) else []
  if hs:prior.update(map(family,hs));locks[str(file.relative_to(ROOT))]=sha(file)
 n=len(prior);rng=random.Random(202611298200);jobs=[]
 for split,N in [('TRAIN',32),('CAL',16),('TEST',32),('ARENA',20)]:
  for geo in ('central','whole'):
   for phase in (('natural',) if split=='ARENA' else ('natural','quiet8')):
    cells=[7*r+c for r in range(1,6) for c in range(1,6)] if geo=='central' else list(range(49))
    for _ in range(N//(2 if split=='ARENA' else 4)):
     while True:
      h=rng.sample(cells,4);f=family(h)
      if f in prior:continue
      start=quiet(h,rng,8) if phase=='quiet8' else h.copy()
      if start is None:continue
      break
     prior.add(f);jobs.append(dict(id=len(jobs),opening=h,start=start,family=f,geometry=geo,phase=phase,split=split,color_order=rng.sample([1,-1],2)))
 assert len(prior)==n+100
 refs=dict(p['refs']);refs.update({str(x.relative_to(ROOT)):sha(x) for x in [P81/'PLAN81.json',P81/'MODEL81.json',P81/'policy81.py',P81/'collect81.py',D/'GA82.json',D/'HIST82.json.gz',D/'ga_ops82.py',D/'history82.py']})
 refs.update(g['sources'])
 z=dict(parent='1a60157e1768215ad2816876b05ca0ee3486bc91',jobs=jobs,arms=arms,seeds=p['seeds'],models=p['models'],binary_sha256=p['binary_sha256'],prior_families=n,prior_locks=locks,refs=refs,workers=6,scan_max_ply=18,late_cut=8,continuation=['C0','U8'],prices=[.002,.005,.01,.02,.04],cal_objective_price=.01,ni_margin=.05,saving_min=.30,root_price=.5,bootstrap_seed=202611298201,bootstrap_reps=4000)
 assert sha(T/'mcts_demo')==z['binary_sha256']
 (D/'PLAN82.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('prior',n,'fresh',len(jobs),'arms',len(arms))
if __name__=='__main__':main()
