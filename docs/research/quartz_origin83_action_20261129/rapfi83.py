"""Rapfi-specific forced-action labels and post-target Bayesian readout.
The native target probe is fully charged, including when the incumbent is retained.
"""
from paths83 import D,ROOT,T,read,sha
import sys,os,json,random,gzip,collections as C,multiprocessing as mp,math
from concurrent.futures import ProcessPoolExecutor
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
P58=D.parent/'quartz_kinetic58_stop_20261128';R=D.parent/'quartz_kinetic37_20261126'
sys.path.insert(0,str(P58));sys.path.insert(0,str(R));import native58 as native;import experiment as e
from policy83 import fit,predict
PRICE=.002
def plan():
 prior,locks=e.historical();prior.update(j['family'] for j in e.read('PLAN.json')['jobs'])
 for path in sorted(D.parent.glob('*/RAPFI_PLAN*.json')):
  if path.parent==D:continue
  q=read(path);n=len(prior);prior.update(j['family'] for j in q.get('jobs',[]) if isinstance(j.get('family'),str))
  if len(prior)>n:locks.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),added=len(prior)-n))
 n=len(prior);rng=random.Random(202611298304);jobs=[]
 for split,N in [('TRAIN',24),('CAL',12),('ARENA',16)]:
  for i in range(N):
   while True:
    r,c=rng.randrange(4,11),rng.randrange(4,11);op=rng.sample([15*x+y for x in range(r-2,r+3) for y in range(c-2,c+3)],6);f=e.family(op)
    if f not in prior:break
   prior.add(f);jobs.append(dict(id=len(jobs),split=split,opening=op,family=f,seed=rng.randrange(2**63),color_order=rng.sample([1,-1],2),arm_order=rng.sample(['Q96','TARGET','BAYES','SELECT'],4)))
 assets=read(R/'RAPFI_LOCK.json')['files']
 for a in assets:assert sha(a['path'])==a['sha256']
 assert sha(e.BRIDGE)=='bacbcfc90f6e4bfd0d9d035455afa3d6667ec32e7fd80cbc1d65a4001b30f64e'
 p=read(D/'PLAN83.json');assert sha(T/'mcts_demo')==p['binary_sha256']
 z=dict(jobs=jobs,prior_families=n,prior_locks=locks,assets=assets,bridge=str(e.BRIDGE),bridge_sha256=sha(e.BRIDGE),binary=str(T/'mcts_demo'),binary_sha256=p['binary_sha256'],price=PRICE,scan_max=40,scope='same frozen Rapfi; first target pair per family/color, both forced continuations Q96 actor/B128 opponent; no NN model transfer; post-target inference pays all probe calls',workers=2)
 (D/'RAPFI_PLAN83.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('RAPFI plan',len(jobs),'prior',n,flush=True)
def setup():
 p=read(D/'RAPFI_PLAN83.json');assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256']
 for a in p['assets']:assert sha(a['path'])==a['sha256']
 e.BIN=T/'mcts_demo';return p
def search(s,h,j,q,cap):
 r=native.rsearch(e,s,h,e.seed(j,len(h)),q,cap if q else 128)
 _,side,w=e.replay(h,'freestyle');assert w is None and r['move'] not in h
 r.update(role='Q' if q else 'B',player=side,ply=len(h));return r
def features(h,r):
 t=r['target'];a,b=t['incumbent'],t['rival'];assert b is not None
 vs=dict(r['votes']);n=max(1,r['visits']);l,u={m:(l,u) for m,l,u in r['partial']['bounds']}[b]
 return [1.,len(h)/225,t['distance']/8,(vs[b]-vs[a])/n,vs[b]/n,vs[a]/n,(t['values'][1]-t['values'][0])/2,t['values'][0],t['values'][1],float(l),float(u),r['root_nn']/96,t['extra_nn']/12]
def continuation(s,h,a,j,actor):
 hh=h+[a];rr=[]
 while True:
  _,side,w=e.replay(hh,'freestyle')
  if w is not None:break
  r=search(s,hh,j,side==actor,96);rr.append(r);hh.append(r['move'])
 return dict(forced=a,history=hh,winner=w,payoff=actor*w,rows=rr,nn=sum(r['nn'] for r in rr),actor_nn=sum(r['nn'] for r in rr if r['role']=='Q'))
def collect(s,j,color,p):
 h=j['opening'].copy();rr=[];pair=None
 while len(h)<=p['scan_max']:
  _,side,w=e.replay(h,'freestyle')
  if w is not None:break
  q=side==color;r=search(s,h,j,q,'T');rr.append(r)
  t=r.get('target')
  if q and t and t['rival'] is not None:
   a,b=t['incumbent'],t['rival'];assert a!=b and a not in h and b not in h
   # Independent same-root control verifies incumbent and root cost equivalence.
   low=search(s,h,j,True,96)
   assert low['move']==a and low['nn']==r['root_nn'] and low['votes']==r['votes'],(a,low['move'],low['nn'],r['root_nn'])
   ca=continuation(s,h,a,j,color);cb=continuation(s,h,b,j,color)
   pair=dict(history=h.copy(),features=features(h,r),incumbent=ca,challenger=cb,low=low,delta=[cb['payoff']-ca['payoff'],cb['actor_nn']-ca['actor_nn']],extra=t['extra_nn'])
   break
  h.append(t['incumbent'] if t else r['move'])
 return dict(job=j,color=color,screen=rr,history=h,pair=pair)
def predict_gate(model,x,kind):
 if model is None:return False
 mu,cov=predict(model,x);cost=mu[1]*8
 v=cov[0][0]-2*PRICE*8*cov[0][1]+(PRICE*8)**2*cov[1][1];gain=mu[0]-PRICE*cost
 return gain-(math.sqrt(max(0,v)) if kind=='RISK' else 0)>0
def play(s,j,color,arm,m):
 h=j['opening'].copy();rr=[];mode=m['selected'] if arm=='SELECT' else 'MEAN' if arm=='BAYES' else arm
 while True:
  _,side,w=e.replay(h,'freestyle')
  if w is not None:break
  q=side==color;r=search(s,h,j,q,96 if mode=='Q96' else 'T');t=r.get('target')
  if q and t and mode in ('MEAN','RISK') and t['rival'] is not None:
   f=features(h,r);use=predict_gate(m['model'],f,mode);r['gate83']=dict(mode=mode,features=f,accepted=use,proposed=t['rival'] if use else t['incumbent'])
   r['move']=r['gate83']['proposed']
  rr.append(r);h.append(r['move'])
 return dict(job=j,color=color,policy=arm,mode=mode,history=h,winner=w,score2=1+color*w,rows=rr,nn=sum(r['nn'] for r in rr))
def worker(arg):
 sp,i,js=arg;p=setup();path=T/f'RAPFI_{sp}_{i}.jsonl.gz';assert not path.exists();ct=C.Counter()
 m=read(D/'RAPFI_MODEL83.json') if sp=='ARENA' else None
 if m:assert m['plan']==sha(D/'RAPFI_PLAN83.json')
 with e.Server(p['binary']) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in js:
   for color in j['color_order']:
    if sp=='ARENA':
     ep={a:play(s,j,color,a,m) for a in j['arm_order']}
     for g in ep.values():ct['games']+=1;ct['moves']+=len(g['rows']);ct['nn']+=g['nn'];ct['target_events']+=sum('target' in r for r in g['rows']);ct['gate_accept']+=sum(r.get('gate83',{}).get('accepted',False) for r in g['rows'])
     f.write(json.dumps(ep,separators=(',',':'),allow_nan=False)+'\n')
    else:
     x=collect(s,j,color,p);ct['screen_nn']+=sum(r['nn'] for r in x['screen']);ct['screen_moves']+=len(x['screen'])
     if x['pair']:
      z=x['pair'];ct['pairs']+=1;ct['control_nn']+=z['low']['nn'];ct['continuations']+=2;ct['continuation_nn']+=z['incumbent']['nn']+z['challenger']['nn'];ct['continuation_moves']+=len(z['incumbent']['rows'])+len(z['challenger']['rows'])
     f.write(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n')
    ct['episodes']+=1
 print('RAPFI',sp,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def run(sp):
 p=setup();jobs=[j for j in p['jobs'] if j['split']==sp];args=[(sp,i,jobs[i::2]) for i in range(p['workers'])]
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['episodes']==len(jobs)*2
 (T/f'RAPFI_{sp}_LOCK.json').write_text(json.dumps(dict(files=fs,counts=dict(ct),plan=sha(D/'RAPFI_PLAN83.json'),source=sha(D/'rapfi83.py'),model=sha(D/'RAPFI_MODEL83.json') if sp=='ARENA' else None),indent=2,sort_keys=True)+'\n');print('RAPFI',sp,dict(ct),flush=True)
def pairs(sp):
 l=read(T/f'RAPFI_{sp}_LOCK.json');assert l['plan']==sha(D/'RAPFI_PLAN83.json') and l['source']==sha(D/'rapfi83.py')
 out=[]
 for f in l['files']:
  assert sha(T/f['file'])==f['sha256']
  for x in e.raw(T/f['file']):
   if x['pair']:out.append((x['job']['id'],x['pair']))
 assert len(out)==l['counts'].get('pairs',0);return out
def fit_model():
 tr=pairs('TRAIN');ca=pairs('CAL');ct=C.Counter(i for i,z in tr)
 model=fit([(z['features'],[z['delta'][0],z['delta'][1]/8],1/ct[i]) for i,z in tr],['RAPFI']) if tr else None
 def calc(rs,mode):
  rows=[]
  for i,z in rs:
   use=mode=='TARGET' or (mode in ('MEAN','RISK') and predict_gate(model,z['features'],mode))
   d,f=z['delta'] if use else (0,0);c=z['extra'] if mode!='Q96' else 0
   rows.append((d,f,c,d-PRICE*(f+c),use))
  n=len(rows)
  return dict(n=n,d=sum(x[0] for x in rows)/max(1,n),f=sum(x[1] for x in rows)/max(1,n),root=sum(x[2] for x in rows)/max(1,n),net=sum(x[3] for x in rows)/max(1,n),accept=sum(x[4] for x in rows))
 metrics={k:calc(ca,k) for k in ('Q96','TARGET','MEAN','RISK')}
 # TARGET is native clipped-value gate, not unconditional challenger; adjust diagnostic below.
 # Select only fitted posterior readout vs Q96; TARGET is arena control.
 valid=[k for k in ('MEAN','RISK') if ca and metrics[k]['d']>=0 and metrics[k]['net']>0]
 selected=max(valid,key=lambda k:metrics[k]['net']) if valid else 'Q96'
 z=dict(model=model,selected=selected,train={k:calc(tr,k) for k in ('Q96','MEAN','RISK')},cal={k:v for k,v in metrics.items() if k!='TARGET'},plan=sha(D/'RAPFI_PLAN83.json'),train_lock=sha(T/'RAPFI_TRAIN_LOCK.json'),cal_lock=sha(T/'RAPFI_CAL_LOCK.json'),price=PRICE,scope='Rapfi-specific post-target action posterior; no transfer; full target cost charged; target control evaluated actual arena')
 (D/'RAPFI_MODEL83.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n');print('RAPFI FIT',z['selected'],'TRAIN',z['train'],'CAL',z['cal'],flush=True)
if __name__=='__main__':
 a=sys.argv[1]
 if a=='plan':plan()
 elif a=='fit':fit_model()
 else:run(a)
