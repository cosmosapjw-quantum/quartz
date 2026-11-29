"""Confirmatory frozen Rapfi cap policies on newly generated independent families."""
from paths89 import D,T,ROOT,P88,read,sha
from rapfi88 import e,ARMS,Server,search
import collections as C,random,json,gzip,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def plan():
 prior,locks=e.historical();prior.update(j['family'] for j in e.read('PLAN.json')['jobs'])
 for path in sorted(D.parent.glob('*/RAPFI_PLAN*.json')):
  if path.parent==D:continue
  js=read(path).get('jobs',[]);n=len(prior);prior.update(j['family'] for j in js if isinstance(j.get('family'),str))
  if len(prior)>n:locks.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),added=len(prior)-n))
 n=len(prior);rng=random.Random(202611308904);jobs=[]
 arms=['Q64','Q80','Q96','ADAPT','HEDGE']
 for i in range(64):
  while True:
   x,y=rng.randrange(4,11),rng.randrange(4,11);h=rng.sample([15*r+c for r in range(x-2,x+3) for c in range(y-2,y+3)],6);f=e.family(h)
   if f not in prior:break
  prior.add(f);jobs.append(dict(id=i,split='ARENA',family=f,opening=h,seed=rng.randrange(2**63),color_order=rng.sample([1,-1],2),arm_order=rng.sample(arms,len(arms))))
 p=read(P88/'RAPFI_PLAN88.json');m=read(P88/'RAPFI_MODEL88.json');binary=T/'mcts_rapfi88'
 assert sha(binary)==p['binary_sha256']
 z=dict(jobs=jobs,prior_families=n,prior_locks=locks,assets=p['assets'],bridge=p['bridge'],bridge_sha256=p['bridge_sha256'],binary=str(binary),binary_sha256=sha(binary),price=p['price'],workers=2,hedge=p['hedge'],table=m['table'],model=sha(P88/'RAPFI_MODEL88.json'),arms=arms,scope='Frozen Origin88 Q64 Q80 Q96 ADAPT HEDGE; same Rapfi B128; no refit')
 (D/'RAPFI_PLAN89.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('plan',len(jobs),n,z['table'])
def setup():
 p=read(D/'RAPFI_PLAN89.json');assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256']
 assert sha(P88/'RAPFI_MODEL88.json')==p['model']
 for a in p['assets']:assert sha(a['path'])==a['sha256']
 e.BIN=T/'mcts_rapfi88';return p
def play(s,j,color,arm,p):
 h=j['opening'].copy();rr=[];cap=p['table'] if arm=='ADAPT' else p['hedge'] if arm=='HEDGE' else int(arm[1:])
 while True:
  _,side,w=e.replay(h,'freestyle')
  if w is not None:break
  r=search(s,h,j,side==color,cap);rr.append(r);h.append(r['move'])
 return dict(job=j,color=color,policy=arm,mode=arm,history=h,winner=w,score2=1+color*w,rows=rr,nn=sum(r['nn'] for r in rr))
def worker(arg):
 i,js=arg;p=setup();path=T/f'RAPFI_ARENA_{i}.jsonl.gz';assert not path.exists();ct=C.Counter()
 with Server(p['binary']) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in js:
   for color in j['color_order']:
    ep={a:play(s,j,color,a,p) for a in j['arm_order']}
    for g in ep.values():ct['games']+=1;ct['moves']+=len(g['rows']);ct['nn']+=g['nn']
    f.write(json.dumps(ep,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 print('RAPFI',i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def run():
 p=setup();js=p['jobs']
 with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,[(i,js[i::2]) for i in range(2)]))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['episodes']==128 and ct['games']==128*len(p['arms'])
 (T/'RAPFI_ARENA_LOCK.json').write_text(json.dumps(dict(files=fs,counts=dict(ct),plan=sha(D/'RAPFI_PLAN89.json'),source=sha(D/'rapfi89.py'),model=p['model']),indent=2,sort_keys=True)+'\n');print('RAPFI ARENA',dict(ct),flush=True)
if __name__=='__main__':
 import sys
 plan() if sys.argv[1]=='plan' else run()
