from pathlib import Path
from theory77 import sha,read
import json,sys,random,collections
D=Path(__file__).resolve().parent;ROOT=D.parents[2];P=D.parent/'quartz_origin76_evolve_20261129';T=ROOT.parent/'quartz_origin77_context_run_20261129'
sys.path.insert(0,str(P))
from plan76 import family
def main():
 old=read(P/'PLAN.json');lock=read(P/'BINARY_LOCK.json')
 assert sha(T/'mcts_demo')==lock['binary_sha256']
 for f,h in lock['source_sha256'].items():assert sha(ROOT/f)==h
 seeds=(101,41,211)
 for s in seeds:assert sha(Path(old['models'][str(s)]['path']))==old['models'][str(s)]['sha256']
 prior=set();locks={}
 for p in sorted(D.parent.glob('quartz_*/PLAN.json')):
  if p.parent==D:continue
  j=read(p).get('jobs',[])
  hs=[x['opening'] for x in j if isinstance(x,dict) and isinstance(x.get('opening'),list) and len(x['opening'])==4 and all(type(a)==int and 0<=a<49 for a in x['opening'])] if isinstance(j,list) else []
  if hs:prior.update(map(family,hs));locks[str(p.relative_to(ROOT))]=sha(p)
 n=len(prior);rng=random.Random(202611297700);jobs=[]
 for geo in ('central','whole'):
  cells=[7*r+c for r in range(1,6) for c in range(1,6)] if geo=='central' else list(range(49))
  for _ in range(6):
   while True:
    h=rng.sample(cells,4);f=family(h)
    if f not in prior:break
   prior.add(f);jobs.append(dict(id=len(jobs),opening=h,family=f,geometry=geo,color_order=rng.sample([1,-1],2)))
 assert len(prior)==n+12
 arch=read(D/'ARCHIVE77.json');a={r['id']:r['genes'] for r in arch['archive']};ga=read(D/'GA77.json')
 parent=a['G0_08'];arms={'U8':dict(genes=[],mode='ORIGINAL',adaptive=False)}
 for m in ('ORIGINAL','ADD','AND','OR','XOR'):arms['PARENT' if m=='ORIGINAL' else m]=dict(genes=parent,mode=m,adaptive=True)
 for id in ('G0_00','G0_04'):arms['LOW_'+id]=dict(genes=a[id],mode='ORIGINAL',adaptive=True)
 for c in ga['children']:arms[c['id']]=dict(genes=c['genes'],mode='ORIGINAL',adaptive=True)
 z=dict(parent='2a6c5f8ce348d1f7dd658462faeec12f436241e4',jobs=jobs,arms=arms,seeds=seeds,models={str(s):old['models'][str(s)] for s in seeds},binary_sha256=lock['binary_sha256'],prior_families=n,prior_locks=locks,archive_sha256=sha(D/'ARCHIVE77.json'),ga_sha256=sha(D/'GA77.json'),workers=4,expected_games=12*3*2*len(arms),target=8,bootstrap_seed=202611297701,bootstrap_reps=4000)
 (D/'PLAN77.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('fresh families',n,'+',len(jobs),'arms',len(arms),'games',z['expected_games'])
if __name__=='__main__':main()
