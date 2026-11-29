from pathlib import Path
import json,sys,hashlib,random,collections
D=Path(__file__).resolve().parent;ROOT=D.parents[2];P77=D.parent/'quartz_origin77_context_20261129';P76=D.parent/'quartz_origin76_evolve_20261129';P75=D.parent/'quartz_origin75_typed_20261129';T=ROOT.parent/'quartz_origin78_voc_run_20261129'
sys.path.insert(0,str(P76))
from plan76 import family
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 arch=read(P77/'ARCHIVE77.json')['archive'];ga=read(D/'GA78.json')
 s=''.join(r['id']+' '+','.join(r['genes'])+' '+','.join(str(round(x,9)) for x in r['fitness']['cases'])+'\n' for r in arch)
 (D/'archive.txt').write_text(s);assert sha(D/'archive.txt')==ga['input_sha256']
 old=read(P76/'PLAN.json');lock=read(P76/'BINARY_LOCK.json')
 assert sha(T/'mcts_demo')==lock['binary_sha256']
 for f,h in lock['source_sha256'].items():assert sha(ROOT/f)==h
 seeds=(101,41,211)
 for s in seeds:assert sha(old['models'][str(s)]['path'])==old['models'][str(s)]['sha256']
 prior=set();locks={}
 for p in sorted(D.parent.glob('quartz_*/PLAN*.json')):
  if p.parent==D:continue
  j=read(p).get('jobs',[])
  hs=[x['opening'] for x in j if isinstance(x,dict) and isinstance(x.get('opening'),list) and len(x['opening'])==4 and all(type(a)==int and 0<=a<49 for a in x['opening'])] if isinstance(j,list) else []
  if hs:prior.update(map(family,hs));locks[str(p.relative_to(ROOT))]=sha(p)
 n=len(prior);rng=random.Random(202611297800);jobs=[]
 for split,N in [('TRAIN',36),('CAL',18),('TEST',24),('ARENA',24)]:
  for geo in ('central','whole'):
   cells=[7*r+c for r in range(1,6) for c in range(1,6)] if geo=='central' else list(range(49))
   for _ in range(N//2):
    while True:
     h=rng.sample(cells,4);f=family(h)
     if f not in prior:break
    prior.add(f);jobs.append(dict(id=len(jobs),opening=h,family=f,geometry=geo,split=split,color_order=rng.sample([1,-1],2)))
 assert len(prior)==n+102
 def arm(g,adaptive=True,mode='ORIGINAL',target=8):return dict(genes=g,adaptive=adaptive,mode=mode,target=target)
 arms={r['id']:arm(r['genes']) for r in arch}
 for p in read(P77/'GA77.json')['children']+ga['children']:arms[p['id']]=arm(p['genes'])
 for n0 in (4,8,12,16):arms['C0' if n0==4 else f'U{n0}']=arm([],False,target=n0)
 arms['ADD']=arm(arms['G0_08']['genes'],mode='ADD')
 assert len(arms)==39
 refs={str(x.relative_to(ROOT)):sha(x) for x in [P76/'budget76.py',P76/'eval76.py',P76/'REFERENCE.json',P75/'MODEL.json',P77/'ARCHIVE77.json',P77/'policy77.py',D/'GA78.json',D/'archive.txt']}
 z=dict(parent='be56db91875619f52777ff181028b496eb7a8b74',sibling='f68a7a48ab1105e04ef53d4857a9eef4a3559e99',jobs=jobs,arms=arms,seeds=seeds,models={str(s):old['models'][str(s)] for s in seeds},binary_sha256=lock['binary_sha256'],prior_families=n,prior_locks=locks,refs=refs,workers=4,reference_caps=[32,96],scan_plies=8,shrinkage=8,prices=[0,.001,.003,.01,.03,.1,.3],root_price=.5,bootstrap_seed=202611297801,bootstrap_reps=4000)
 (D/'PLAN78.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
 print('prior families',z['prior_families'],'new',len(jobs),'arms',len(arms),'max root samples',78*len(seeds),'workers',z['workers'])
if __name__=='__main__':main()
