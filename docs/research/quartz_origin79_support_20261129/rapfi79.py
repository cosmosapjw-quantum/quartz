"""Exploratory separate 15x15 fixed-cap scope; not learned-controller transfer."""
from plan79 import D,ROOT,T,read,sha
import sys,json,random,gzip,collections as C,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
P58=D.parent/'quartz_kinetic58_stop_20261128';R=D.parent/'quartz_kinetic37_20261126'
sys.path.insert(0,str(P58));sys.path.insert(0,str(R))
import native58 as native
import experiment as e
def plan():
 prior,locks=e.historical();old=e.read('PLAN.json');prior.update(j['family'] for j in old['jobs'])
 for path in sorted(D.parent.glob('*/RAPFI_PLAN*.json')):
  if path.parent==D:continue
  q=read(path);n=len(prior);prior.update(j['family'] for j in q.get('jobs',[]) if isinstance(j.get('family'),str))
  if len(prior)>n:locks.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),added=len(prior)-n))
 n=len(prior);rng=random.Random(202611297904);jobs=[]
 for i in range(8):
  while True:
   r,c=rng.randrange(4,11),rng.randrange(4,11)
   op=rng.sample([15*x+y for x in range(r-2,r+3) for y in range(c-2,c+3)],6);f=e.family(op)
   if f not in prior:break
  prior.add(f);jobs.append(dict(id=i,opening=op,family=f,seed=rng.randrange(2**63),color_order=rng.sample([1,-1],2),arm_order=rng.sample(['Q96','Q128'],2)))
 assets=read(R/'RAPFI_LOCK.json')['files']
 for a in assets:assert sha(a['path'])==a['sha256']
 assert sha(e.BRIDGE)=='bacbcfc90f6e4bfd0d9d035455afa3d6667ec32e7fd80cbc1d65a4001b30f64e'
 p=read(D/'PLAN79.json');assert sha(T/'mcts_demo')==p['binary_sha256']
 q=dict(jobs=jobs,prior_families=n,prior_locks=locks,assets=assets,bridge=str(e.BRIDGE),bridge_sha256=sha(e.BRIDGE),binary=str(T/'mcts_demo'),binary_sha256=p['binary_sha256'],scope='same Rapfi evaluator 15x15 freestyle; Q96/Q128 separately against B128; not adaptive transfer',workers=2)
 (D/'RAPFI_PLAN79.json').write_text(json.dumps(q,indent=2,sort_keys=True)+'\n');print('RAPFI_PLAN',len(jobs),n,flush=True)
def worker(arg):
 i,js=arg;e.BIN=T/'mcts_demo';p=read(D/'RAPFI_PLAN79.json');path=T/f'RAPFI79_{i}.jsonl.gz';assert not path.exists();ct=C.Counter()
 assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256']
 for a in p['assets']:assert sha(a['path'])==a['sha256']
 with e.Server(p['binary']) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in js:
   for color in j['color_order']:
    games={}
    for arm in j['arm_order']:
     h=j['opening'].copy();rr=[]
     while True:
      _,side,w=e.replay(h,'freestyle')
      if w is not None:break
      q=side==color;r=native.rsearch(e,s,h,e.seed(j,len(h)),q,int(arm[1:]) if q else 128)
      assert 'target' not in r
      r.update(arm='Q' if q else 'B',player=side,ply=len(h));rr.append(r);h.append(r['move'])
     z=dict(job=j,color=color,policy=arm,history=h,winner=w,score2=1+color*w,rows=rr,nn=sum(r['nn'] for r in rr));games[arm]=z
     ct['games']+=1;ct['moves']+=len(rr);ct['nn']+=z['nn']
    f.write(json.dumps(games,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 print('RAPFI79_SHARD',i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def run():
 p=read(D/'RAPFI_PLAN79.json');tasks=[(i,p['jobs'][i::2]) for i in range(2)]
 with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,tasks))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['games']==32 and ct['episodes']==16
 (T/'RAPFI_LOCK79.json').write_text(json.dumps(dict(files=fs,counts=dict(ct),plan=sha(D/'RAPFI_PLAN79.json'),source=sha(D/'rapfi79.py')),indent=2,sort_keys=True)+'\n');print('RAPFI79',dict(ct),flush=True)
if __name__=='__main__':plan() if sys.argv[1]=='plan' else run()
