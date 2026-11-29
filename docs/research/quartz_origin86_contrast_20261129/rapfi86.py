"""Rapfi-specific forced-action labels and post-target Bayesian readout.
The native target probe is fully charged, including when the incumbent is retained.
"""
from paths86 import D,ROOT,T,P85,P84,P83,read,sha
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
 n=len(prior);rng=random.Random(202611298604);jobs=[]
 for split,N in [('TRAIN',16),('CAL',8),('ARENA',12)]:
  for i in range(N):
   while True:
    r,c=rng.randrange(4,11),rng.randrange(4,11);op=rng.sample([15*x+y for x in range(r-2,r+3) for y in range(c-2,c+3)],6);f=e.family(op)
    if f not in prior:break
   prior.add(f);jobs.append(dict(id=len(jobs),split=split,stratum=('ANY','ANY','EARLY','LATE')[i%4] if split!='ARENA' else 'ANY',opening=op,family=f,seed=rng.randrange(2**63),color_order=rng.sample([1,-1],2),arm_order=rng.sample(['Q96','TARGET','POST85','PRE85','POSTNEW','PRENEW','SELECT'],7)))
 assets=read(R/'RAPFI_LOCK.json')['files']
 for a in assets:assert sha(a['path'])==a['sha256']
 assert sha(e.BRIDGE)=='bacbcfc90f6e4bfd0d9d035455afa3d6667ec32e7fd80cbc1d65a4001b30f64e'
 binary=T/'mcts_rapfi84';p=dict(binary_sha256=sha(binary))
 z=dict(jobs=jobs,prior_families=n,prior_locks=locks,assets=assets,bridge=str(e.BRIDGE),bridge_sha256=sha(e.BRIDGE),binary=str(binary),binary_sha256=p['binary_sha256'],price=PRICE,scan_max=40,scope='same frozen Rapfi; first target pair per family/color, both forced continuations Q96 actor/B128 opponent; no NN model transfer; pre-target resident callback pays all probe calls; no root rerun during play',workers=2)
 (D/'RAPFI_PLAN86.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('RAPFI plan',len(jobs),'prior',n,flush=True)
def setup():
 p=read(D/'RAPFI_PLAN86.json');assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256']
 for a in p['assets']:assert sha(a['path'])==a['sha256']
 e.BIN=T/'mcts_rapfi84';return p
def prefeature(p):
 n=max(1,p['visits']);a,b=p['incumbent'],p['rival']
 return [1.,len(p['history'])/225,p['distance']/8,(p['n_rival']-p['n_inc'])/n,p['n_rival']/n,p['n_inc']/n,*p['bounds_inc'],*p['bounds_rival'],p['root_nn']/96,float(p['prior_best']==a),float(p['prior_best']==b)]
def from_pair(z,r):
 t=r['target'];a,b=t['incumbent'],t['rival'];low=z['low'];v=dict(low['votes']);bd={a:[l,u] for a,l,u in low['partial']['bounds']}
 return dict(history=z['history'],incumbent=a,rival=b,distance=t['distance'],prior_best=t['prior_best'],root_nn=low['nn'],visits=low['visits'],n_inc=v[a],n_rival=v[b],bounds_inc=bd[a],bounds_rival=bd[b])
class GateServer(e.Server):
 def __init__(self,bin):
  self.mode84='OFF';self.model84=None;self.last84=None;self.stratum='ANY';super().__init__(bin)
 def request(self,q):
  self.last84=None
  gate=q['cmd']=='research_rapfi_k53' and self.mode84!='OFF'
  if gate:q=dict(q,pre_gate84=True)
  a=super().request(q)
  if a.get('type')!='rapfi84_prefix':return a
  assert gate and a['history']==q['history'] and a['seed']==q['seed']
  pre={k:v for k,v in a.items() if k not in ('transport_ns','cpu_ns')}
  buy=self.mode84=='FORCE' or (self.mode84=='PRE' and pregate(self.model84,prefeature(pre))) or (self.mode84=='STRATIFIED' and (self.stratum=='ANY' or (self.stratum=='EARLY' and len(pre['history'])<16) or (self.stratum=='LATE' and len(pre['history'])>=16)))
  b=super().request(dict(cmd='rapfi84_choice',buy=buy))
  assert b['purchase84']==dict(prefix=pre,buy=buy)
  assert b['NN_calls']==pre['root_nn']
  if not buy:assert 'target' not in b and b['physical_nn']==pre['root_nn'] and b['best']==pre['incumbent']
  else:assert b['target']['incumbent']==pre['incumbent'] and b['target']['rival']==pre['rival']
  b['cpu_ns']=[x+y for x,y in zip(a['cpu_ns'],b['cpu_ns'])];b['transport_ns']+=a['transport_ns']
  self.last84=b['purchase84'];return b
def pregate(model,x):
 if model is None:return False
 mu,_=predict(model,x)
 return mu[0]-PRICE*8*mu[1]>0
def search(s,h,j,q,cap):
 r=native.rsearch(e,s,h,e.seed(j,len(h)),q,cap if q else 128)
 _,side,w=e.replay(h,'freestyle');assert w is None and r['move'] not in h
 r.update(role='Q' if q else 'B',player=side,ply=len(h));
 if s.last84 is not None:r['purchase84']=s.last84
 return r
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
  q=side==color;s.mode84='STRATIFIED';s.stratum=j['stratum'];r=search(s,h,j,q,'T');s.mode84='OFF';rr.append(r)
  t=r.get('target')
  if q and t and t['rival'] is not None:
   a,b=t['incumbent'],t['rival'];assert a!=b and a not in h and b not in h
   # Independent same-root control verifies incumbent and root cost equivalence.
   low=search(s,h,j,True,96)
   assert low['move']==a and low['nn']==r['root_nn'] and low['votes']==r['votes'],(a,low['move'],low['nn'],r['root_nn'])
   s.mode84='DECLINE';decline=search(s,h,j,True,'T');s.mode84='OFF'
   assert decline['purchase84']['buy'] is False and decline['move']==low['move'] and decline['nn']==low['nn'] and decline['votes']==low['votes']
   ca=continuation(s,h,a,j,color);cb=continuation(s,h,b,j,color)
   pair=dict(history=h.copy(),features=features(h,r),incumbent=ca,challenger=cb,low=low,delta=[cb['payoff']-ca['payoff'],cb['actor_nn']-ca['actor_nn']],extra=t['extra_nn'],pre=r['purchase84']['prefix'],native_switch=t['chosen']==b,decline=decline)
   break
  h.append(t['incumbent'] if t else r['move'])
 return dict(job=j,color=color,screen=rr,history=h,pair=pair)
def predict_gate(model,x,kind):
 if model is None:return False
 mu,cov=predict(model,x);cost=mu[1]*8
 v=cov[0][0]-2*PRICE*8*cov[0][1]+(PRICE*8)**2*cov[1][1];gain=mu[0]-PRICE*cost
 return gain-(math.sqrt(max(0,v)) if kind=='RISK' else 0)>0
def postgate(model,x):
 if model is None:return False
 mu,_=predict(model,x);return mu[0]-PRICE*8*mu[1]>0
def strata(x):
 return (int(x[1]>=16/225),int(x[6]>0))
def signcost_fit(rs):
 vals=(-2,-1,0,1,2);ct=C.Counter(i for i,z in rs);allc=C.Counter();allf=C.Counter();local={}
 for i,z in rs:
  w=1/ct[i];d,f=z['delta'];assert d in vals;k=str(strata(z['features']));c=local.setdefault(k,dict(count=C.Counter(),cost=C.Counter()))
  allc[d]+=w;allf[d]+=w*f;c['count'][d]+=w;c['cost'][d]+=w*f
 def arr(c):return [float(c.get(d,0.)) for d in vals]
 return dict(vals=list(vals),count=arr(allc),cost=arr(allf),local={k:dict(count=arr(v['count']),cost=arr(v['cost'])) for k,v in local.items()},weight=sum(allc.values()),n=len(rs))
def signcost_predict(model,x):
 vals=model['vals'];c=model['count'];f=model['cost'];n=sum(c);loc=model['local'].get(str(strata(x)),dict(count=[0.]*5,cost=[0.]*5))
 prior=[(u+.5)/(n+2.5) for u in c];p=[(u+4*q)/(sum(loc['count'])+4) for u,q in zip(loc['count'],prior)]
 # Conditional signed future costs shrink to category-global, then zero prior.
 mean=[(u+3*(ff/(cc+1)))/(nn+3) for u,ff,cc,nn in zip(loc['cost'],f,c,loc['count'])]
 return sum(d*q for d,q in zip(vals,p)),sum(q*m for q,m in zip(p,mean))
def newgate(model,x):
 d,f=signcost_predict(model,x);return d>=0 and d-PRICE*f>0
def play(s,j,color,arm,m):
 h=j['opening'].copy();rr=[];mode=m['selected'] if arm=='SELECT' else arm
 while True:
  _,side,w=e.replay(h,'freestyle')
  if w is not None:break
  q=side==color;s.mode84='PRE' if mode in ('PRE85','PRENEW') else 'FORCE' if mode in ('TARGET','POST85','POSTNEW') else 'OFF';s.model84=m['old_pre'] if mode=='PRE85' else m['pre']
  r=search(s,h,j,q,96 if mode=='Q96' else 'T');t=r.get('target')
  if q and mode in ('POST85','PRE85','POSTNEW','PRENEW') and t and t['rival'] is not None:
   f=features(h,r);switch=postgate(m['old_post'],f) if mode in ('POST85','PRE85') else newgate(m['post'],f);r['post86']=dict(features=f,switch=switch,native_move=r['move'])
   r['move']=t['rival'] if switch else t['incumbent']
  rr.append(r);h.append(r['move'])
 return dict(job=j,color=color,policy=arm,mode=mode,history=h,winner=w,score2=1+color*w,rows=rr,nn=sum(r['nn'] for r in rr))
def worker(arg):
 sp,i,js=arg;p=setup();path=T/f'RAPFI_{sp}_{i}.jsonl.gz';assert not path.exists();ct=C.Counter()
 m=read(D/'RAPFI_MODEL86.json') if sp=='ARENA' else None
 if m:assert m['plan']==sha(D/'RAPFI_PLAN86.json')
 with GateServer(p['binary']) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in js:
   for color in j['color_order']:
    if sp=='ARENA':
     ep={a:play(s,j,color,a,m) for a in j['arm_order']}
     for g in ep.values():ct['games']+=1;ct['moves']+=len(g['rows']);ct['nn']+=g['nn'];ct['target_events']+=sum('target' in r for r in g['rows']);ct['opportunities']+=sum('purchase84' in r for r in g['rows']);ct['purchases']+=sum(r.get('purchase84',{}).get('buy',False) for r in g['rows'])
     f.write(json.dumps(ep,separators=(',',':'),allow_nan=False)+'\n')
    else:
     x=collect(s,j,color,p);ct['screen_nn']+=sum(r['nn'] for r in x['screen']);ct['screen_moves']+=len(x['screen'])
     if x['pair']:
      z=x['pair'];ct['pairs']+=1;ct['control_nn']+=z['low']['nn']+z['decline']['nn'];ct['continuations']+=2;ct['continuation_nn']+=z['incumbent']['nn']+z['challenger']['nn'];ct['continuation_moves']+=len(z['incumbent']['rows'])+len(z['challenger']['rows'])
     f.write(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n')
    ct['episodes']+=1
 print('RAPFI',sp,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def run(sp):
 p=setup();jobs=[j for j in p['jobs'] if j['split']==sp];args=[(sp,i,jobs[i::2]) for i in range(p['workers'])]
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['episodes']==len(jobs)*2
 (T/f'RAPFI_{sp}_LOCK.json').write_text(json.dumps(dict(files=fs,counts=dict(ct),plan=sha(D/'RAPFI_PLAN86.json'),source=sha(D/'rapfi86.py'),model=sha(D/'RAPFI_MODEL86.json') if sp=='ARENA' else None),indent=2,sort_keys=True)+'\n');print('RAPFI',sp,dict(ct),flush=True)
def pairs(sp):
 l=read(T/f'RAPFI_{sp}_LOCK.json');assert l['plan']==sha(D/'RAPFI_PLAN86.json') and l['source']==sha(D/'rapfi86.py')
 out=[]
 for f in l['files']:
  assert sha(T/f['file'])==f['sha256']
  for x in e.raw(T/f['file']):
   if x['pair']:out.append((x['job']['id'],x['pair']))
 assert len(out)==l['counts'].get('pairs',0);return out
def fit_data(tr,ca,hist,old):
 allr=hist+tr;ct=C.Counter(i for i,z in allr);post=signcost_fit(allr)
 labs=[]
 for fold in range(3):
  tt=[(i,z) for i,z in allr if i%3!=fold];vv=[(i,z) for i,z in allr if i%3==fold];mm=signcost_fit(tt)
  for i,z in vv:
   d,f=z['delta'] if newgate(mm,z['features']) else (0,0)
   labs.append((prefeature(z['pre']),[d,(f+z['extra'])/8],1/ct[i]))
 assert len(labs)==len(allr);pre=fit(labs,['RAPFI_PRE86'])
 def calc(rs,mode):
  rr=[]
  for i,z in rs:
   use=mode in ('TARGET','POST85','POSTNEW') or (mode=='PRE85' and pregate(old['pre'],prefeature(z['pre']))) or (mode=='PRENEW' and pregate(pre,prefeature(z['pre'])))
   sw=z['native_switch'] if mode=='TARGET' else postgate(old['post'],z['features']) if mode in ('POST85','PRE85') else newgate(post,z['features'])
   d,f=z['delta'] if use and sw else (0,0);c=z['extra'] if use else 0
   rr.append((d,f,c,d-PRICE*(f+c),use,sw and use))
  n=len(rr)
  return dict(n=n,d=sum(x[0] for x in rr)/max(1,n),f=sum(x[1] for x in rr)/max(1,n),root=sum(x[2] for x in rr)/max(1,n),net=sum(x[3] for x in rr)/max(1,n),buy=sum(x[4] for x in rr),switch=sum(x[5] for x in rr))
 names=('Q96','TARGET','POST85','PRE85','POSTNEW','PRENEW');cal={k:calc(ca,k) for k in names}
 valid=[k for k in ('PRENEW','POSTNEW') if ca and cal[k]['d']>=0 and cal[k]['net']>0]
 selected=max(valid,key=lambda k:cal[k]['net']) if valid else 'Q96'
 return dict(model=pre,pre=pre,post=post,old_pre=old['pre'],old_post=old['post'],selected=selected,history=len(hist),train={k:calc(tr,k) for k in names},cal=cal)
def history():
 hist=[];locks={}
 for origin,folder in ((83,P83),(84,P84),(85,P85)):
  for sp in ('TRAIN','CAL'):
   lock=read(folder/f'RAPFI_{sp}_LOCK.json')
   for f in lock['files']:
    fp=folder/f['file'];assert sha(fp)==f['sha256'];locks[str(fp.relative_to(ROOT))]=f['sha256']
    for x in e.raw(fp):
     if not x['pair']:continue
     z=x['pair'];r=x['screen'][-1];z=dict(z,pre=z.get('pre',from_pair(z,r)),native_switch=r['target']['chosen']==r['target']['rival'])
     hist.append((origin*10000+x['job']['id'],z))
 assert len(hist)==77
 return hist,locks
def fit_model():
 tr=pairs('TRAIN');ca=pairs('CAL');hist,locks=history();old=read(P85/'RAPFI_MODEL85.json');z=fit_data(tr,ca,hist,old)
 z.update(history_locks=locks,plan=sha(D/'RAPFI_PLAN86.json'),train_lock=sha(T/'RAPFI_TRAIN_LOCK.json'),cal_lock=sha(T/'RAPFI_CAL_LOCK.json'),price=PRICE,scope='family weighted Dirichlet payoff classes and shrunk conditional signed costs; post nonnegative expected payoff guard, OOF pre-purchase full cost; actual frozen native callback')
 (D/'RAPFI_MODEL86.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n');print('RAPFI FIT',z['selected'],'TRAIN',z['train'],'CAL',z['cal'],'POST',z['post'],flush=True)
if __name__=='__main__':
 a=sys.argv[1]
 if a=='plan':plan()
 elif a=='fit':fit_model()
 else:run(a)
