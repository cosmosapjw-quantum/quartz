from paths83 import D,ROOT,P82,T,read,sha,family,quiet
import random,json
def main():
 p=read(P82/'PLAN82.json');g=read(D/'GA83.json');arms=dict(p['arms']);assert len(arms)==75
 for c in g['children']:arms[c['id']]=dict(genes=c['genes'],adaptive=True,mode='ORIGINAL',target=8)
 assert len(arms)==81
 prior=set();locks={}
 for file in sorted(D.parent.glob('quartz_*/PLAN*.json'))+sorted(D.parent.glob('quartz_*/HISTORY_PLAN*.json'))+sorted(D.parent.glob('quartz_*/A1_PLAN*.json')):
  if file.parent==D:continue
  js=read(file).get('jobs',[]);hs=[x['opening'] for x in js if isinstance(x,dict) and isinstance(x.get('opening'),list) and len(x['opening'])==4 and all(type(a)==int and 0<=a<49 for a in x['opening'])] if isinstance(js,list) else []
  if hs:prior.update(map(family,hs));locks[str(file.relative_to(ROOT))]=sha(file)
 n=len(prior);rng=random.Random(202611298300);jobs=[]
 for split,N in [('TRAIN',24),('CAL',12),('TEST',24),('ARENA',16)]:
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
 assert len(prior)==n+76
 refs=dict(p['refs']);refs.update({str(x.relative_to(ROOT)):sha(x) for x in [P82/'PLAN82.json',P82/'MODEL82.json',P82/'history_bridge82.py',P82/'HISTORY_PLAN82.json',D/'GA83.json',D/'HIST83.json.gz',D/'ga_ops83.py',D/'history83.py',D/'action83.py',ROOT/'src/mcts_server/k47_nn.rs']})
 refs.update(g['sources'])
 z=dict(parent='d36dfd7e905ab7838d3d46dea17fb7be75aacadf',jobs=jobs,arms=arms,seeds=p['seeds'],models=p['models'],binary_sha256=sha(T/'mcts_demo'),regime='HISTORY82',prior_families=n,prior_locks=locks,refs=refs,workers=6,scan_max_ply=18,late_cut=8,continuation=['C0','U8'],price=.01,ni_margin=.05,saving_min=.30,bootstrap_seed=202611298301,bootstrap_reps=4000)
 assert z['binary_sha256']==read(P82/'HISTORY_PLAN82.json')['binary']
 (D/'PLAN83.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('prior',n,'fresh',len(jobs),'arms',len(arms),'binary',z['binary_sha256'])
if __name__=='__main__':main()
