from paths82 import D,ROOT,T,read,sha
import sys,json,random,gzip,collections as C,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
P58=D.parent/'quartz_kinetic58_stop_20261128';R=D.parent/'quartz_kinetic37_20261126'
sys.path.insert(0,str(P58));sys.path.insert(0,str(R));import native58 as native;import experiment as e
def plan():
 prior,locks=e.historical();prior.update(j['family'] for j in e.read('PLAN.json')['jobs'])
 for path in sorted(D.parent.glob('*/RAPFI_PLAN*.json')):
  if path.parent==D:continue
  q=read(path);n=len(prior);prior.update(j['family'] for j in q.get('jobs',[]) if isinstance(j.get('family'),str))
  if len(prior)>n:locks.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),added=len(prior)-n))
 n=len(prior);rng=random.Random(202611298204);jobs=[]
 for i in range(16):
  while True:
   r,c=rng.randrange(4,11),rng.randrange(4,11);op=rng.sample([15*x+y for x in range(r-2,r+3) for y in range(c-2,c+3)],6);f=e.family(op)
   if f not in prior:break
  prior.add(f);jobs.append(dict(id=i,opening=op,family=f,seed=rng.randrange(2**63),color_order=rng.sample([1,-1],2),arm_order=rng.sample(['Q96','TARGET','RETAIN'],3)))
 assets=read(R/'RAPFI_LOCK.json')['files']
 for a in assets:assert sha(a['path'])==a['sha256']
 assert sha(e.BRIDGE)=='bacbcfc90f6e4bfd0d9d035455afa3d6667ec32e7fd80cbc1d65a4001b30f64e'
 p=read(D/'PLAN82.json');assert sha(T/'mcts_demo')==p['binary_sha256']
 z=dict(jobs=jobs,prior_families=n,prior_locks=locks,assets=assets,bridge=str(e.BRIDGE),bridge_sha256=sha(e.BRIDGE),binary=str(T/'mcts_demo'),binary_sha256=p['binary_sha256'],scope='same Rapfi, native k48 Q96 and k53 target readout each vs B128; hybrid proof for both Quartz arms; fixed 5-visit child probe; RETAIN gate switches only if clipped challenger advantage > .1; no learned 7x7 threshold transfer',workers=2)
 (D/'RAPFI_PLAN82.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('RAPFI plan',len(jobs),n,flush=True)
def worker(arg):
 i,js=arg;e.BIN=T/'mcts_demo';p=read(D/'RAPFI_PLAN82.json');path=T/f'RAPFI82_{i}.jsonl.gz';ct=C.Counter()
 assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256']
 for a in p['assets']:assert sha(a['path'])==a['sha256']
 with e.Server(p['binary']) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in js:
   for color in j['color_order']:
    ep={}
    for arm in j['arm_order']:
     h=j['opening'].copy();rr=[]
     while True:
      _,side,w=e.replay(h,'freestyle')
      if w is not None:break
      q=side==color;r=native.rsearch(e,s,h,e.seed(j,len(h)),q,('T' if arm in ('TARGET','RETAIN') else 96) if q else 128)
      if q and arm=='RETAIN' and 'target' in r:
       t=r['target'];proposed=r['move'];margin=t['values'][1]-t['values'][0] if t['rival'] is not None else 0.
       accept=proposed!=t['incumbent'] and margin>.1
       r['retention82']=dict(proposed=proposed,margin=margin,accepted=accept)
       r['move']=proposed if accept else t['incumbent']
       ct['retention_events']+=1;ct['retention_accept']+=accept
      r.update(arm='Q' if q else 'B',player=side,ply=len(h));rr.append(r);h.append(r['move'])
      if 'target' in r:
       t=r['target'];ct['target_events']+=1;ct['target_extra']+=t['extra_nn'];ct['target_compared']+=t['rival'] is not None;ct['target_switch']+=t['chosen']!=t['incumbent']
     g=dict(job=j,color=color,policy=arm,history=h,winner=w,score2=1+color*w,rows=rr,nn=sum(r['nn'] for r in rr));ep[arm]=g;ct['games']+=1;ct['moves']+=len(rr);ct['nn']+=g['nn']
    f.write(json.dumps(ep,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 print('RAPFI',i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def run():
 p=read(D/'RAPFI_PLAN82.json');args=[(i,p['jobs'][i::2]) for i in range(2)]
 with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['games']==96
 (T/'RAPFI_LOCK82.json').write_text(json.dumps(dict(files=fs,counts=dict(ct),plan=sha(D/'RAPFI_PLAN82.json'),source=sha(D/'rapfi82.py')),indent=2,sort_keys=True)+'\n');print('RAPFI81',dict(ct),flush=True)
if __name__=='__main__':plan() if sys.argv[1]=='plan' else run()
