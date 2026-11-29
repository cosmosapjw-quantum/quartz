from paths89 import D,ROOT,P88,P87,P86,P85,P84,P83,T,read,sha,family,quiet
import random,json
def main():
 p=read(P88/'PLAN88.json');g=read(D/'GA89.json');arms=dict(p['arms']);assert len(arms)==111
 for c in g['children']:arms[c['id']]=dict(genes=c['genes'],adaptive=True,mode='ORIGINAL',target=8)
 assert len(arms)==117
 prior=set();locks={}
 for file in sorted(D.parent.glob('quartz_*/PLAN*.json'))+sorted(D.parent.glob('quartz_*/HISTORY_PLAN*.json'))+sorted(D.parent.glob('quartz_*/A1_PLAN*.json')):
  if file.parent==D:continue
  js=read(file).get('jobs',[]);hs=[x['opening'] for x in js if isinstance(x,dict) and isinstance(x.get('opening'),list) and len(x['opening'])==4 and all(type(a)==int and 0<=a<49 for a in x['opening'])] if isinstance(js,list) else []
  if hs:prior.update(map(family,hs));locks[str(file.relative_to(ROOT))]=sha(file)
 n=len(prior);rng=random.Random(202611308900);jobs=[]
 for split,N in [('TRAIN',16),('CAL',8),('TEST',16),('ARENA',64)]:
  for geo in ('central','whole'):
   for phase in (('natural',) if split=='ARENA' else ('natural','quiet8')):
    cells=[7*r+c for r in range(1,6) for c in range(1,6)] if geo=='central' else list(range(49))
    for ix in range(N//(2 if split=='ARENA' else 4)):
     while True:
      h=rng.sample(cells,4);f=family(h)
      if f in prior:continue
      start=quiet(h,rng,8) if phase=='quiet8' else h.copy()
      if start is None:continue
      break
     prior.add(f);jobs.append(dict(id=len(jobs),opening=h,start=start,family=f,geometry=geo,phase=phase,split=split,stress=False,color_order=rng.sample([1,-1],2)))
 assert len(prior)==n+104
 refs={k:v for k,v in p['refs'].items() if k!='src/mcts_server/k47_nn.rs'};refs.update({str(x.relative_to(ROOT)):sha(x) for x in [P88/'PLAN88.json',P88/'MODEL88.json',P87/'PLAN87.json',P87/'MODEL87.json',P87/'early87.py',P87/'arena87.py',P87/'bridge87.py',P86/'MODEL86.json',P85/'MODEL85.json',P84/'MODEL84.json',D/'GA89.json',D/'HIST89.json.gz',D/'ga_ops89.py',D/'history89.py',P83/'action83.py']})
 refs.update(g['sources'])
 z=dict(parent='9b61f065f8ffa713c4fd7fcc3e19b7f1108d94f6',jobs=jobs,arms=arms,seeds=p['seeds'],models=p['models'],binary_sha256=sha(T/'mcts_frozen88'),regime='HISTORY82',stages=[0,1,2,4],screen_rule='paired first and minimum prior margin per phase; same root deduplicated, both roles; scan through18',target_pool='UNION',new_binary_pending=True,prior_families=n,prior_locks=locks,refs=refs,workers=6,scan_max_ply=18,late_cut=8,continuation=['C0','U8'],price=.01,ni_margin=.05,saving_min=.30,bootstrap_seed=202611308901,bootstrap_reps=4000)
 assert z['binary_sha256']==read(P88/'BINARY88.json')['binary']
 (D/'PLAN89.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('prior',n,'fresh',len(jobs),'arms',len(arms),'binary',z['binary_sha256'])
if __name__=='__main__':main()
