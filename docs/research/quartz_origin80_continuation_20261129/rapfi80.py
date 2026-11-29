"""Rapfi-specific k36 allocation experiment, fixed common proof, no k47 hybrid."""
from plan80 import D,ROOT,T,read,sha
import sys,time,json,random,gzip,collections as C,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
R=D.parent/'quartz_kinetic37_20261126'
sys.path.insert(0,str(R));import experiment as e
def plan():
 prior,locks=e.historical();old=e.read('PLAN.json');prior.update(j['family'] for j in old['jobs'])
 for path in sorted(D.parent.glob('*/RAPFI_PLAN*.json')):
  if path.parent==D:continue
  q=read(path);n=len(prior);prior.update(j['family'] for j in q.get('jobs',[]) if isinstance(j.get('family'),str))
  if len(prior)>n:locks.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),added=len(prior)-n))
 n=len(prior);rng=random.Random(202611298004);jobs=[]
 for sp,N in [('TRAIN',24),('CAL',16),('ARENA',24)]:
  for i in range(N):
   while True:
    r,c=rng.randrange(4,11),rng.randrange(4,11)
    op=rng.sample([15*x+y for x in range(r-2,r+3) for y in range(c-2,c+3)],6);f=e.family(op)
    if f not in prior:break
   prior.add(f);jobs.append(dict(id=len(jobs),split=sp,opening=op,family=f,seed=rng.randrange(2**63),color_order=rng.sample([1,-1],2),arm_order=rng.sample(['Q96','Q128','AD'],3)))
 assets=read(R/'RAPFI_LOCK.json')['files']
 for a in assets:assert sha(a['path'])==a['sha256']
 assert sha(e.BRIDGE)=='bacbcfc90f6e4bfd0d9d035455afa3d6667ec32e7fd80cbc1d65a4001b30f64e'
 p=read(D/'PLAN80.json');assert sha(T/'mcts_demo')==p['binary_sha256']
 q=dict(jobs=jobs,prior_families=n,prior_locks=locks,assets=assets,bridge=str(e.BRIDGE),bridge_sha256=sha(e.BRIDGE),binary=str(T/'mcts_demo'),binary_sha256=p['binary_sha256'],scope='same Rapfi k36 evaluator; common tactical proof; locked Q96/Q128/AD against unlocked B128; unlike Origin79 no k47 partial proof; new Rapfi-specific table from terminal continuation, not NN thresholds',workers=2,scan_max=12,shrinkage=4,prices=[0,.002,.005,.01,.02,.05,.1],bootstrap_seed=202611298005,bootstrap_reps=4000)
 (D/'RAPFI_PLAN80.json').write_text(json.dumps(q,indent=2,sort_keys=True)+'\n');print('RAPFI_PLAN',len(jobs),n,flush=True)
def setup():
 p=read(D/'RAPFI_PLAN80.json');assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256']
 for a in p['assets']:assert sha(a['path'])==a['sha256']
 e.BIN=T/'mcts_demo';return p
def compact(a,cpu,wall):
 return dict(move=a['best'],nn=a['NN_calls'],visits=a['visits'],kind='CERTIFICATE' if a['proof']['gate'] is not None else a['cause'],gate=a['proof']['gate'],selected_cap=a['cap'],votes=e.votes(a['result']) or [],native=e.small(a),cpu_ns=cpu,wall_ns=wall,certificate_checks=a.get('certificate_checks',0))
def request(s,j,h,arm,table=None):
 t=time.perf_counter_ns();cpu=time.process_time_ns()
 if arm=='AD':
  assert table is not None
  a=s.search(h,e.seed(j,len(h)),None,True,horizons=table)
 else:a=s.search(h,e.seed(j,len(h)),int(arm[1:]),arm.startswith('Q'))
 return a,compact(a,time.process_time_ns()-cpu+sum(a['cpu_ns']),time.perf_counter_ns()-t)
def continuation(s,j,h,m):
 _,actor,w=e.replay(h,'freestyle');assert w is None;hh=h+[m];rr=[]
 while True:
  _,side,w=e.replay(hh,'freestyle')
  if w is not None:break
  arm='Q96' if side==actor else 'B128';_,r=request(s,j,hh,arm);r.update(player=side,arm=arm);rr.append(r);hh.append(r['move'])
 return dict(actor=actor,forced=m,history=hh,winner=w,payoff=actor*w,rows=rr,nn=sum(x['nn'] for x in rr))
def collect(s,j,p):
 h=j['opening'].copy();scr=[];low=None
 while len(h)<=p['scan_max']:
  _,side,w=e.replay(h,'freestyle')
  if w is not None:break
  a,r=request(s,j,h,'Q96');scr.append(dict(history=h.copy(),q=r))
  if a['bin'] is not None:low=(a,r);break
  if len(h)==p['scan_max']:break
  _,b=request(s,j,h,'B128');scr[-1]['b']=b;h.append(b['move'])
 z=dict(job=j,history=h,screen=scr,eligible=low is not None)
 if low is None:return z
 a,r=low;b,r2=request(s,j,h,'Q128')
 assert a['bin']==b['bin'] and a['proof']==b['proof'] and a['root_eval']==b['root_eval'] and a['prefix']['result']==b['prefix']['result'] and a['probe']==b['probe']
 acts=sorted({r['move'],r2['move']});cont={str(m):continuation(s,j,h,m) for m in acts}
 gain=cont[str(r2['move'])]['payoff']-cont[str(r['move'])]['payoff']
 z.update(bin=a['bin'],Q96=r,Q128=r2,continuations=cont,gain=gain,extra=max(0,r2['nn']-r['nn']),changed=r['move']!=r2['move'])
 return z
def worker(arg):
 sp,i,jobs=arg;p=setup();path=T/f'RAPFI_{sp}_{i}.jsonl.gz';assert not path.exists();ct=C.Counter()
 model=read(D/'RAPFI_MODEL80.json') if sp=='ARENA' else None
 if model:assert model['plan']==sha(D/'RAPFI_PLAN80.json') and model['train_lock']==sha(T/'RAPFI_TRAIN_LOCK.json') and model['cal_lock']==sha(T/'RAPFI_CAL_LOCK.json')
 with e.Server(p['binary']) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in jobs:
   if sp!='ARENA':
    r=collect(s,j,p);f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');ct['screened']+=1;ct['eligible']+=r['eligible'];ct['screen_nn']+=sum(x['q']['nn']+x.get('b',{}).get('nn',0) for x in r['screen'])
    if r['eligible']:ct['additional_root_nn']+=r['Q128']['nn'];ct['continuations']+=len(r['continuations']);ct['continuation_nn']+=sum(x['nn'] for x in r['continuations'].values());ct['continuation_moves']+=sum(len(x['rows']) for x in r['continuations'].values())
   else:
    for color in j['color_order']:
     ep={}
     for arm in j['arm_order']:
      h=j['opening'].copy();rr=[]
      while True:
       _,side,w=e.replay(h,'freestyle')
       if w is not None:break
       _,r=request(s,j,h,arm if side==color else 'B128',model['table']);r.update(player=side,arm='Q' if side==color else 'B');rr.append(r);h.append(r['move'])
      z=dict(job=j,color=color,policy=arm,history=h,winner=w,score2=1+color*w,rows=rr,nn=sum(r['nn'] for r in rr));ep[arm]=z
      ct['games']+=1;ct['moves']+=len(rr);ct['nn']+=z['nn']
     f.write(json.dumps(ep,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 print('RAPFI',sp,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def run(sp):
 p=setup();js=[j for j in p['jobs'] if j['split']==sp];args=[(sp,i,js[i::2]) for i in range(2)]
 with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert (ct['games']==len(js)*2*3 if sp=='ARENA' else ct['screened']==len(js))
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'RAPFI_PLAN80.json'),source=sha(D/'rapfi80.py'),model=sha(D/'RAPFI_MODEL80.json') if sp=='ARENA' else None)
 (T/f'RAPFI_{sp}_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('RAPFI',sp,dict(ct),flush=True)
def data(sp):
 l=read(T/f'RAPFI_{sp}_LOCK.json');assert l['plan']==sha(D/'RAPFI_PLAN80.json') and l['source']==sha(D/'rapfi80.py');out=[]
 for f in l['files']:
  assert sha(T/f['file'])==f['sha256']
  with gzip.open(T/f['file'],'rt') as ff:out.extend(json.loads(x) for x in ff)
 return [r for r in out if r['eligible']]
def fit():
 p=setup();tr,ca=data('TRAIN'),data('CAL');assert tr and ca
 g=sum(x['gain'] for x in tr)/len(tr);c=sum(x['extra'] for x in tr)/len(tr)
 bins=[]
 for i in range(8):
  q=[x for x in tr if x['bin']==i];k=p['shrinkage'];bins.append(dict(n=len(q),gain=(sum(x['gain'] for x in q)+k*g)/(len(q)+k),cost=(sum(x['extra'] for x in q)+k*c)/(len(q)+k)))
 def metrics(xs,tab):
  return dict(n=len(xs),gain=sum(r['gain'] for r in xs if tab[r['bin']]==128)/len(xs),nn=sum(r['Q128' if tab[r['bin']]==128 else 'Q96']['nn'] for r in xs)/len(xs),buy=sum(tab[r['bin']]==128 for r in xs),changed=sum(tab[r['bin']]==128 and r['changed'] for r in xs))
 limit=(metrics(ca,[96]*8)['nn']+metrics(ca,[128]*8)['nn'])/2
 cand=[]
 for pr in p['prices']+[None]:
  tab=[128 if pr is not None and b['gain']-pr*b['cost']>0 else 96 for b in bins];m=metrics(ca,tab);cand.append(dict(price=pr,table=tab,cal=m,feasible=m['nn']<=limit+1e-9))
 best=min([x for x in cand if x['feasible']],key=lambda x:(-x['cal']['gain'],x['cal']['nn'],x['cal']['buy'],tuple(x['table'])))
 out=dict(**best,train=metrics(tr,best['table']),bins=bins,grid=cand,limit=limit,train_fixed96=metrics(tr,[96]*8),train_fixed128=metrics(tr,[128]*8),cal_fixed96=metrics(ca,[96]*8),cal_fixed128=metrics(ca,[128]*8),plan=sha(D/'RAPFI_PLAN80.json'),source=sha(D/'rapfi80.py'),train_lock=sha(T/'RAPFI_TRAIN_LOCK.json'),cal_lock=sha(T/'RAPFI_CAL_LOCK.json'))
 (D/'RAPFI_MODEL80.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('RAPFI_MODEL',json.dumps({k:v for k,v in out.items() if k not in ('grid','bins')}),flush=True)
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='plan':plan()
 elif mode=='fit':fit()
 else:run(mode)
