"""Corrected successor snapshot. Requires a fresh explicit plan/run context.
Origin94 executed rapfi94.py and raw evidence remain immutable.
Only history ownership and activation/provenance guards change.
"""
from paths94 import *
from rapfi88 import e,Server as Old
from policy83 import fit,predict
import os,select,time,json,gzip,collections as C,random,sys,multiprocessing as mp,math
from concurrent.futures import ProcessPoolExecutor
PRICE=.002
ARMS=('Q64','Q96','PROBE_LOW','PROBE_ALWAYS','PROBE_LEARN','SELECT')
EXECUTED_D=D;EXECUTED_T=T;SOURCE=Path(__file__).resolve()
def bind_context(context,run):
 global D,T
 d=Path(context).resolve();t=Path(run).resolve()
 if d==EXECUTED_D or t==EXECUTED_T:raise ValueError('successor requires a fresh context and run directory')
 D,T=d,t

def context_guard():
 if D==EXECUTED_D or T==EXECUTED_T:raise ValueError('successor inactive: bind a fresh context and run directory')

def source_guard(p):
 if p.get('source')!=sha(SOURCE) or p.get('runner_source')!=str(SOURCE) or p.get('run_context')!=str(T):
  raise ValueError('successor source/run-context mismatch; frozen Origin94 plan is not valid')

def plan():
 context_guard();assert not (D/'RAPFI_PLAN94.json').exists(), 'refuse replacing an existing plan'
 prior,locks=e.historical();prior.update(j['family'] for j in e.read('PLAN.json')['jobs'])
 for path in sorted(D.parent.glob('*/RAPFI_PLAN*.json')):
  if path.parent==D:continue
  js=read(path).get('jobs',[]);n=len(prior);prior.update(j['family'] for j in js if isinstance(j.get('family'),str))
  if len(prior)>n:locks.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),added=len(prior)-n))
 n=len(prior);rng=random.Random(202611309404);jobs=[]
 for sp,N in [('TRAIN',12),('CAL',8),('ARENA',24)]:
  for i in range(N):
   while True:
    x,y=rng.randrange(4,11),rng.randrange(4,11);h=rng.sample([15*r+c for r in range(x-2,x+3) for c in range(y-2,y+3)],6);f=e.family(h)
    if f not in prior:break
   prior.add(f);jobs.append(dict(id=len(jobs),split=sp,family=f,opening=h,seed=rng.randrange(2**63),color_order=rng.sample([1,-1],2),arm_order=rng.sample(list(ARMS),len(ARMS))))
 p=read(P93/'RAPFI_PLAN93.json')
 z=dict(jobs=jobs,prior_families=n,prior_locks=locks,assets=p['assets'],bridge=p['bridge'],bridge_sha256=p['bridge_sha256'],binary=str(T/'mcts_rapfi94'),binary_sha256=sha(T/'mcts_rapfi94'),old_binary=str(T93/'mcts_rapfi93'),old_binary_sha256=sha(T93/'mcts_rapfi93'),price=PRICE,workers=2,scan_max=40,source=sha(SOURCE),runner_source=str(SOURCE),run_context=str(T),native_source=sha(ROOT/'src/mcts_server/rapfi_k36.rs'),input_contract=sha(D/'INPUT94.json'),scope='same Rapfi B128, first actual resident probe32-39 chooses remaining cap64/96; fixed Q96 continuation; no post64-law pooling; execution and audit timing separated')
 (D/'RAPFI_PLAN94.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('PLAN RAPFI94',len(jobs),n,flush=True)

def setup():
 context_guard()
 p=read(D/'RAPFI_PLAN94.json');source_guard(p)
 assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256']
 assert sha(SOURCE)==p['source']
 for a in p['assets']:assert sha(a['path'])==a['sha256']
 e.BIN=Path(p['binary']);return p

class Server(Old):
 def request(self,q):
  if not q.get('probe94'):return super().request(q)
  cpu=[time.clock_gettime_ns(c) for c in self.clocks];t=time.perf_counter_ns();deadline=time.monotonic()+40
  def send(x):self.p.stdin.write((json.dumps(x,separators=(',',':'))+'\n').encode());self.p.stdin.flush()
  send(q);got=None
  while True:
   while b'\n' not in self.buf:
    dt=deadline-time.monotonic()
    if dt<=0 or not select.select([self.p.stdout],[],[],dt)[0]:raise RuntimeError('native timeout')
    x=os.read(self.p.stdout.fileno(),65536)
    if not x:raise RuntimeError('native EOF')
    self.buf+=x;assert len(self.buf)<8*1024*1024
   line,self.buf=self.buf.split(b'\n',1);a=json.loads(line)
   if a.get('type')=='rapfi94_prefix':
    assert got is None;got=a;buy=bool(self.choose(a));send(dict(cmd='rapfi94_choice',buy=buy))
   else:break
  a['transport_ns']=time.perf_counter_ns()-t;a['cpu_ns']=[time.clock_gettime_ns(c)-v for c,v in zip(self.clocks,cpu)]
  if got:assert a['probe94']==dict(prefix=got,buy=buy)
  return a

def x(pre):
 r=pre['result'];vs=e.votes(r);b=r['best'];n=pre['visits'];d=pre['distance'];i=next(i for i,z in enumerate(vs) if z[0]==b);v=sorted((z[1] for z in vs),reverse=True)
 return [1.,len(pre['history'])/225,n/64,pre['root_nn']/64,(d if d is not None else 96)/96,v[0]/max(1,n),(v[0]-v[1])/max(1,n) if len(v)>1 else 1.,float(i==0),float(pre['anchor']==b)]

def moments(m,pre):
 u,V=predict(m,x(pre));var=max(0.,V[0][0]+PRICE*PRICE*V[1][1]-2*PRICE*V[0][1])
 return dict(payoff=u[0],cost=u[1],net=u[0]-PRICE*u[1],net_mean_variance=var,covariance=V)

def gate(m,pre):
 if m is None:return False
 z=moments(m,pre);return z['payoff']>=0 and z['net']>0

def verify(a,q,deep=False):
 """Receipt audit outside execution timer. No fabricated covariance certificates."""
 h=q['history'];board,side,w=e.replay(h,'freestyle');assert w is None
 assert a['history']==h and a['seed']==q['seed'] and a['player']==side and a['best'] not in h
 assert a['requested_cap']==q['cap'] and a['horizons'] is None and a['threads']==1
 if a['cause']=='PARTIAL47':
  assert a['NN_calls']==a['visits']==0 and a['partial']['cert']==a['best'] and 'probe94' not in a;return
 z=dict(a);orig=a.get('original_move')
 if orig is not None:z['best']=orig
 p=a.get('probe94')
 if not p or not p['buy']:e.check(z,dict(q,cmd='research_rapfi_k36'))
 else:
  pre=p['prefix'];r=pre['result'];assert pre['history']==h and pre['seed']==q['seed'] and a['cap']==96
  assert pre['root_nn']==r['evaluator_calls'] and pre['visits']==r['root_n'] and (pre['visits']>=32 or pre['root_nn']>=32) and pre['visits']<=39
  assert pre['distance']==e.reach(r) and pre['wave']==a['probe_wave'] and r==a['probe'] and pre['bin']==a['bin']
  mid=a['prefix']['result'];n=mid['root_n'];nn=mid['evaluator_calls'];d=e.reach(mid);k=pre['wave'];pb=a['prefix']['budget']
  assert a['initial']['evaluator_calls']==1 and pb['used_nn']+pb['unused']==15 and nn==pb['used_nn']+1 and n==pb['visits']<=16
  for i,ww in enumerate(a['waves']):
   cap=64 if i<k else 96;assert (n,nn,d)==(ww['before_n'],ww['before_nn'],ww['before_d'])
   bb=ww['budget'];assert bb['target']==cap-nn and bb['cap']==min(8,cap-n) and d is not None and d<=cap-n and bb['used_nn']+bb['unused']==bb['target']
   n+=bb['visits'];nn+=bb['used_nn'];d=ww['after_d'];assert n==ww['after_n'] and nn==ww['after_nn'] and nn<=cap and n<=cap
   if i+1==k:assert (n,nn,d)==(pre['visits'],pre['root_nn'],pre['distance'])
  assert (n,nn,d)==(a['visits'],a['NN_calls'],e.reach(a['result']))
  assert a['result']['root_n']==n and a['result']['evaluator_calls']==nn and z['best']==a['result']['best']
  assert a['cause']=='NN_TARGET' and nn==96 or a['cause']=='VISIT_CAP' and n==96 or a['cause']=='VOTE_LOCK' and n<96 and nn<96 and (d is None or d>96-n)
  assert a['hooks']['ledger']['iterations']==n
 if p:
  assert p['prefix']['result']==a['probe'] and p['prefix']['root_nn']<=a['NN_calls'] and a['cap']==(96 if p['buy'] else 64)
 if deep and a.get('partial') is not None and a['NN_calls']>0:
  from audit_rapfi83 import a as v
  bd=v.replay_proof(h,15,a['partial']);assert a['best']==v.v.changed(a['original_move'],e.votes(a['result']),bd,15)

def execute(s,h,j,own,mode,m=None):
 _,side,w=e.replay(h,'freestyle');assert w is None
 probing=own and mode.startswith('PROBE');cap=64 if probing else int(mode[1:]) if own else 128
 q=dict(cmd='research_rapfi_k48' if own else 'research_rapfi_k36',history=h.copy(),seed=e.seed(j,len(h)),cap=cap,horizons=None,lock=bool(own),trace=False)
 if own and cap==64:q['budget88']=True
 if probing:
  q['probe94']=True;s.choose=lambda pre:mode=='PROBE_ALWAYS' or mode=='PROBE_LEARN' and gate(m,pre)
 c=time.process_time_ns();t=time.perf_counter_ns();a=s.request(q);exec_cpu=time.process_time_ns()-c+sum(a['cpu_ns']);exec_wall=time.perf_counter_ns()-t
 assert 'error' not in a,a
 ac=time.process_time_ns();at=time.perf_counter_ns();verify(a,q)
 audit_cpu=time.process_time_ns()-ac;audit_wall=time.perf_counter_ns()-at
 p=a.get('probe94')
 if p:assert p['buy']==s.choose(p['prefix'])
 return dict(move=a['best'],nn=a['NN_calls'],visits=a['visits'],votes=e.votes(a['result']),ply=len(h),player=side,role='Q' if own else 'B',mode=mode if own else 'B128',cpu_ns=exec_cpu,wall_ns=exec_wall,audit_cpu_ns=audit_cpu,audit_wall_ns=audit_wall,probe94=p,receipt=a,request=q)

def search(s,h,j,color,mode,m=None):
 _,side,w=e.replay(h,'freestyle');assert w is None
 return execute(s,h,j,side==color,mode,m)

def cont(s,h,a,j,color):
 hh=h+[a];rr=[]
 while True:
  _,side,w=e.replay(hh,'freestyle')
  if w is not None:break
  r=search(s,hh,j,color,'Q96');rr.append(r);hh.append(r['move'])
 return dict(forced=a,history=hh,winner=w,payoff=color*w,rows=rr,nn=sum(r['nn'] for r in rr),actor_nn=sum(r['nn'] for r in rr if r['role']=='Q'))

def collect(s,j,color,p):
 h=j['opening'].copy();rr=[];pair=None
 while len(h)<=p['scan_max']:
  _,side,w=e.replay(h,'freestyle')
  if w is not None:break
  r=search(s,h,j,color,'Q64');rr.append(r)
  if side==color and r['nn']>0:
   lo=search(s,h,j,color,'PROBE_LOW');hi=search(s,h,j,color,'PROBE_ALWAYS')
   assert lo['move']==r['move'] and lo['nn']==r['nn'] and lo['probe94']['prefix']==hi['probe94']['prefix']
   z0=cont(s,h,lo['move'],j,color);same=lo['move']==hi['move'];z1=z0 if same else cont(s,h,hi['move'],j,color)
   dr=hi['nn']-lo['nn'];df=z1['actor_nn']-z0['actor_nn'];dy=z1['payoff']-z0['payoff'];assert dr>=0
   pair=dict(history=h.copy(),lo=lo,hi=hi,delta=[dy,dr+df],root_delta=dr,future_delta=df,features=x(lo['probe94']['prefix']),cont0=z0,cont1=z1,same=same,nn=lo['nn']+hi['nn']+z0['nn']+(0 if same else z1['nn']),context='firstprobe_cap64_vs96_fixed_Q96_B128_reset_each_root')
   break
  h.append(r['move'])
 return dict(job=j,color=color,screen=rr,pair=pair)

def play(s,j,color,arm,m):
 h=j['opening'].copy();rr=[];mode=m['selected'] if arm=='SELECT' else arm
 while True:
  _,side,w=e.replay(h,'freestyle')
  if w is not None:break
  r=search(s,h,j,color,mode,m['model']);rr.append(r);h.append(r['move'])
 return dict(job=j,color=color,policy=arm,mode=mode,history=h,winner=w,score2=1+color*w,rows=rr,nn=sum(r['nn'] for r in rr))

def worker(arg):
 sp,i,js,context,runpath=arg;bind_context(context,runpath);p=setup();path=T/f'RAPFI_{sp}_{i}.jsonl.gz';assert not path.exists();ct=C.Counter();m=read(D/'RAPFI_MODEL94.json') if sp=='ARENA' else None
 if sp in ('CAL','ARENA'):
  frozen=read(D/'RAPFI_TRAIN_MODEL94.json');assert frozen['source']==sha(SOURCE) and frozen['train_lock']==sha(T/'RAPFI_TRAIN_LOCK.json')
 if m:assert m['train_model']==sha(D/'RAPFI_TRAIN_MODEL94.json') and m['cal_lock']==sha(T/'RAPFI_CAL_LOCK.json')
 with Server(p['binary']) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in js:
   for color in j['color_order']:
    if m:
     ep={a:play(s,j,color,a,m) for a in j['arm_order']}
     a,b=ep['Q64'],ep['PROBE_LOW'];assert all(a[k]==b[k] for k in ('history','winner','score2','nn'))
     assert [(r['move'],r['nn']) for r in a['rows']]==[(r['move'],r['nn']) for r in b['rows']]
     for g in ep.values():ct['games']+=1;ct['moves']+=len(g['rows']);ct['nn']+=g['nn']
    else:
     ep=collect(s,j,color,p);ct['screen_nn']+=sum(r['nn'] for r in ep['screen'])
     if ep['pair']:ct['pairs']+=1;ct['pair_nn']+=ep['pair']['nn'];ct['continuations']+=1+int(not ep['pair']['same'])
    f.write(json.dumps(ep,separators=(',',':'),allow_nan=False)+'\n');f.flush();ct['episodes']+=1
 print('RAPFI94',sp,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))

def run(sp):
 p=setup();js=[j for j in p['jobs'] if j['split']==sp]
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,[(sp,i,js[i::2],str(D),str(T)) for i in range(2)]))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['episodes']==len(js)*2
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'RAPFI_PLAN94.json'),source=sha(SOURCE),model=sha(D/'RAPFI_MODEL94.json') if sp=='ARENA' else None)
 (T/f'RAPFI_{sp}_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print(sp,dict(ct),flush=True)

def pairs(sp):
 context_guard()
 l=read(T/f'RAPFI_{sp}_LOCK.json');assert l['plan']==sha(D/'RAPFI_PLAN94.json') and l['source']==sha(SOURCE);out=[]
 for f in l['files']:
  p=T/f['file'];assert sha(p)==f['sha256']
  for ep in e.raw(p):
   if ep['pair']:out.append((ep['job']['family'],ep['pair']))
 return out

def stat(rs,m,mode):
 v=[];buys=0
 for family,z in rs:
  buy=mode in ('Q96','PROBE_ALWAYS') or mode=='PROBE_LEARN' and gate(m,z['lo']['probe94']['prefix']);buys+=buy;v.append(z['delta'] if buy else [0.,0.])
 n=len(v);d=sum(z[0] for z in v)/n;c=sum(z[1] for z in v)/n
 return dict(n=n,d=d,c=c,net=d-PRICE*c,buys=buys)

def fit_train():
 rs=pairs('TRAIN');ct=C.Counter(f for f,z in rs);m=fit([(z['features'],z['delta'],1/ct[f]) for f,z in rs],['PROBE94_FIRST'])
 z=dict(model=m,source=sha(SOURCE),train_lock=sha(T/'RAPFI_TRAIN_LOCK.json'),plan=sha(D/'RAPFI_PLAN94.json'),train={a:stat(rs,m,a) for a in ('Q64','PROBE_ALWAYS','PROBE_LEARN')},uncertainty='joint matrix-normal posterior mean variance, fitted working model, no calibrated confidence certificate')
 (D/'RAPFI_TRAIN_MODEL94.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('RAPFI94 TRAIN FIT',z['train'],flush=True)

def select_model():
 context_guard()
 tr=read(D/'RAPFI_TRAIN_MODEL94.json');m=tr['model'];ca=pairs('CAL');cal={a:stat(ca,m,a) for a in ('Q64','PROBE_ALWAYS','PROBE_LEARN')};valid=[a for a,z in cal.items() if z['d']>=0 and z['net']>0]
 z=dict(model=m,selected=max(valid,key=lambda a:cal[a]['net']) if valid else 'Q64',train=tr['train'],cal=cal,train_model=sha(D/'RAPFI_TRAIN_MODEL94.json'),cal_lock=sha(T/'RAPFI_CAL_LOCK.json'),plan=sha(D/'RAPFI_PLAN94.json'))
 (D/'RAPFI_MODEL94.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('RAPFI94 SELECT',z['selected'],cal,flush=True)

if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--context',required=True);ap.add_argument('--run',required=True);ap.add_argument('action',choices=['plan','TRAIN','fit','CAL','select','ARENA']);args=ap.parse_args();bind_context(args.context,args.run)
 a=args.action;plan() if a=='plan' else fit_train() if a=='fit' else select_model() if a=='select' else run(a)
