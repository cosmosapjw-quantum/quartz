"""Post64 actual resident continuation; distinct fixed NNUE experiment."""
from paths93 import *
from rapfi88 import e,Server as Old,search as oldsearch,continuation
from policy83 import fit,predict
import os,select,time,json,gzip,collections as C,random,sys,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
PRICE=.002;ARMS=('Q64','Q96','POST_ALWAYS','POST_LEARN','SELECT')
def plan():
 prior,locks=e.historical();prior.update(j['family'] for j in e.read('PLAN.json')['jobs'])
 for path in sorted(D.parent.glob('*/RAPFI_PLAN*.json')):
  if path.parent==D:continue
  js=read(path).get('jobs',[]);n=len(prior);prior.update(j['family'] for j in js if isinstance(j.get('family'),str))
  if len(prior)>n:locks.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),added=len(prior)-n))
 n=len(prior);rng=random.Random(202611309304);jobs=[]
 for sp,N in [('TRAIN',12),('CAL',8),('ARENA',24)]:
  for i in range(N):
   while True:
    x,y=rng.randrange(4,11),rng.randrange(4,11);h=rng.sample([15*r+c for r in range(x-2,x+3) for c in range(y-2,y+3)],6);f=e.family(h)
    if f not in prior:break
   prior.add(f);jobs.append(dict(id=len(jobs),split=sp,family=f,opening=h,seed=rng.randrange(2**63),color_order=rng.sample([1,-1],2),arm_order=rng.sample(list(ARMS),len(ARMS))))
 p=read(P88/'RAPFI_PLAN88.json');z=dict(jobs=jobs,prior_families=n,prior_locks=locks,assets=p['assets'],bridge=p['bridge'],bridge_sha256=p['bridge_sha256'],binary=str(T/'mcts_rapfi93'),binary_sha256=sha(T/'mcts_rapfi93'),old_binary=p['binary_sha256'],price=PRICE,workers=2,scan_max=40,scope='same Rapfi B128 opponent, post64 actual stopped resident snapshot then extend same tree to96; no fixed96 equivalence assumption')
 (D/'RAPFI_PLAN93.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('PLAN RAPFI',len(jobs),n)
def setup():
 p=read(D/'RAPFI_PLAN93.json');assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256'] and sha(T/'mcts_rapfi88')==p['old_binary']
 for a in p['assets']:assert sha(a['path'])==a['sha256']
 e.BIN=T/'mcts_rapfi93';return p
class Server(Old):
 def request(self,q):
  if not q.get('post93'):return super().request(q)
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
   if a.get('type')=='rapfi93_prefix':
    assert got is None;got=a;buy=bool(self.choose(a));send(dict(cmd='rapfi93_choice',buy=buy))
   else:break
  a['transport_ns']=time.perf_counter_ns()-t;a['cpu_ns']=[time.clock_gettime_ns(c)-v for c,v in zip(self.clocks,cpu)]
  if got:assert a['post93']==dict(prefix=got,buy=buy)
  return a
def x(pre):
 r=pre['result'];vs=e.votes(r);b=r['best'];n=pre['visits'];d=pre['distance'];i=next(i for i,z in enumerate(vs) if z[0]==b);v=sorted((z[1] for z in vs),reverse=True)
 return [1.,len(pre['history'])/225,n/64,pre['root_nn']/64,(d if d is not None else 96)/96,v[0]/max(1,n),(v[0]-v[1])/max(1,n) if len(v)>1 else 1.,float(i==0),float(pre['probe']['best']==b)]
def gate(m,pre):
 if m is None:return False
 d,c=predict(m,x(pre))[0];return d>=0 and d-PRICE*c>0
def verify(a,h,j):
 q=dict(cmd='research_rapfi_k36',history=h,seed=e.seed(j,len(h)),cap=64,horizons=None,lock=True,trace=False)
 assert a['history']==h and a['seed']==q['seed']
 if a['cause']=='PARTIAL47':
  assert a['NN_calls']==a['visits']==0 and a['partial']['cert']==a['best'] and 'post93' not in a;return
 z=dict(a)
 if a['original_move'] is not None:z['best']=a['original_move']
 p=a.get('post93')
 if not p or not p['buy']:
  e.check(z,q);return
 pre=p['prefix'];r=pre['result'];assert pre['history']==h and a['cap']==96 and pre['root_nn']==r['evaluator_calls'] and pre['visits']==r['root_n']
 assert pre['cause'] in ('VISIT_CAP','NN_TARGET','VOTE_LOCK')
 assert pre['distance']==e.reach(r) and pre['root_nn']<=64 and pre['visits']<=64
 assert pre['cause']=='NN_TARGET' and pre['root_nn']==64 or pre['cause']=='VISIT_CAP' and pre['visits']==64 or pre['cause']=='VOTE_LOCK' and pre['visits']<64 and pre['root_nn']<64 and (pre['distance'] is None or pre['distance']>64-pre['visits'])
 n=a['prefix']['result']['root_n'];nn=a['prefix']['result']['evaluator_calls'];d=e.reach(a['prefix']['result']);k=pre['wave']
 for i,w in enumerate(a['waves']):
  if i==k:assert (n,nn,d)==(pre['visits'],pre['root_nn'],pre['distance'])
  cap=64 if i<k else 96;assert (n,nn,d)==(w['before_n'],w['before_nn'],w['before_d'])
  b=w['budget'];assert b['target']==cap-nn and b['cap']==min(8,cap-n) and d is not None and d<=cap-n
  n+=b['visits'];nn+=b['used_nn'];d=w['after_d'];assert n==w['after_n'] and nn==w['after_nn'] and nn<=cap and n<=cap
 if k==len(a['waves']):assert (n,nn,d)==(pre['visits'],pre['root_nn'],pre['distance'])
 assert (n,nn,d)==(a['visits'],a['NN_calls'],e.reach(a['result'])) and a['cause'] in ('VISIT_CAP','NN_TARGET','VOTE_LOCK')
 assert a['cause']=='NN_TARGET' and nn==96 or a['cause']=='VISIT_CAP' and n==96 or a['cause']=='VOTE_LOCK' and n<96 and nn<96 and (d is None or d>96-n)
 # Independent proof replacement, actual final votes.
 from audit_rapfi83 import a as v
 bd=v.replay_proof(h,15,a['partial']);assert a['best']==v.v.changed(a['original_move'],e.votes(a['result']),bd,15)
 assert a['hooks']['ledger']['iterations']==n
def post(s,h,j,mode,m=None):
 s.choose=lambda z:mode=='POST_ALWAYS' or mode=='POST_LEARN' and gate(m,z)
 q=dict(cmd='research_rapfi_k48',history=h,seed=e.seed(j,len(h)),cap=64,horizons=None,lock=True,trace=False,budget88=True,post93=True)
 t=time.perf_counter_ns();c=time.process_time_ns();a=s.request(q);assert 'error' not in a,a;verify(a,h,j)
 p=a.get('post93')
 if p:assert p['buy']==s.choose(p['prefix'])
 _,side,w=e.replay(h,'freestyle');assert w is None
 return dict(move=a['best'],nn=a['NN_calls'],ply=len(h),player=side,role='Q',cpu_ns=time.process_time_ns()-c+sum(a['cpu_ns']),wall_ns=time.perf_counter_ns()-t,post93=p,receipt=a)
def search(s,h,j,color,mode,m=None):
 _,side,w=e.replay(h,'freestyle');assert w is None
 if side!=color:return oldsearch(s,h,j,False,128)
 if mode.startswith('POST'):return post(s,h,j,mode,m)
 return oldsearch(s,h,j,True,int(mode[1:]))
def cont(s,h,a,j,color):
 # Actual terminal continuation same Q96 actor vs B128.
 return continuation(s,h,a,j,color)
def collect(s,j,color,p):
 h=j['opening'].copy();rr=[];pair=None
 while len(h)<=p['scan_max']:
  _,side,w=e.replay(h,'freestyle')
  if w is not None:break
  r=search(s,h,j,color,'Q64');rr.append(r)
  if side==color and r['nn']>0:
   lo=post(s,h,j,'POST_STOP');hi=post(s,h,j,'POST_ALWAYS')
   a=lo['receipt'];b=hi['receipt']
   assert lo['move']==r['move'] and lo['nn']==r['nn'] and lo['post93']['prefix']==hi['post93']['prefix']
   assert a['result']==lo['post93']['prefix']['result']
   z0=cont(s,h,lo['move'],j,color);same=lo['move']==hi['move'];z1=z0 if same else cont(s,h,hi['move'],j,color)
   d=z1['payoff']-z0['payoff'];n=hi['nn']-lo['nn']+z1['actor_nn']-z0['actor_nn']
   pair=dict(history=h.copy(),lo=lo,hi=hi,delta=[d,n],features=x(lo['post93']['prefix']),cont0=z0,cont1=z1,same=same,nn=lo['nn']+hi['nn']+z0['nn']+(0 if same else z1['nn']));break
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
 sp,i,js=arg;p=setup();path=T/f'RAPFI_{sp}_{i}.jsonl.gz';assert not path.exists();ct=C.Counter();m=read(D/'RAPFI_MODEL93.json') if sp=='ARENA' else None
 with Server(p['binary']) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in js:
   for c in j['color_order']:
    if m:
     ep={a:play(s,j,c,a,m) for a in j['arm_order']}
     for g in ep.values():ct['games']+=1;ct['moves']+=len(g['rows']);ct['nn']+=g['nn']
    else:
     ep=collect(s,j,c,p);ct['screen_nn']+=sum(r['nn'] for r in ep['screen'])
     if ep['pair']:ct['pairs']+=1;ct['pair_nn']+=ep['pair']['nn'];ct['continuations']+=1+int(not ep['pair']['same'])
    f.write(json.dumps(ep,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 print('RAPFI',sp,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def run(sp):
 p=setup();js=[j for j in p['jobs'] if j['split']==sp]
 with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,[(sp,i,js[i::2]) for i in range(2)]))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['episodes']==len(js)*2
 (T/f'RAPFI_{sp}_LOCK.json').write_text(json.dumps(dict(files=fs,counts=dict(ct),plan=sha(D/'RAPFI_PLAN93.json'),source=sha(D/'rapfi93.py'),model=sha(D/'RAPFI_MODEL93.json') if sp=='ARENA' else None),indent=2,sort_keys=True)+'\n');print(sp,dict(ct),flush=True)
def pairs(sp):
 l=read(T/f'RAPFI_{sp}_LOCK.json');assert l['plan']==sha(D/'RAPFI_PLAN93.json') and l['source']==sha(D/'rapfi93.py')
 out=[]
 for f in l['files']:
  p=T/f['file'];assert sha(p)==f['sha256']
  for ep in e.raw(p):
   if ep['pair']:out.append((ep['job']['family'],ep['pair']))
 return out
def fit_data(tr,ca):
 ct=C.Counter(f for f,z in tr);m=fit([(z['features'],z['delta'],1/ct[f]) for f,z in tr],['POST64'])
 def stat(rs,mode):
  v=[z['delta'] if mode=='POST_ALWAYS' or mode=='POST_LEARN' and gate(m,z['lo']['post93']['prefix']) else [0,0] for f,z in rs];n=len(v);d=sum(x[0] for x in v)/n;c=sum(x[1] for x in v)/n
  return dict(n=n,d=d,c=c,net=d-PRICE*c,buys=sum(mode=='POST_ALWAYS' or mode=='POST_LEARN' and gate(m,z['lo']['post93']['prefix']) for f,z in rs))
 cal={a:stat(ca,a) for a in ('Q64','POST_ALWAYS','POST_LEARN')};valid=[a for a,z in cal.items() if z['d']>=0 and z['net']>0]
 return dict(model=m,cal=cal,train={a:stat(tr,a) for a in cal},selected=max(valid,key=lambda a:cal[a]['net']) if valid else 'Q64')
def model():
 z=fit_data(pairs('TRAIN'),pairs('CAL'));z.update(plan=sha(D/'RAPFI_PLAN93.json'),train_lock=sha(T/'RAPFI_TRAIN_LOCK.json'),cal_lock=sha(T/'RAPFI_CAL_LOCK.json'))
 (D/'RAPFI_MODEL93.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('RAPFI FIT',z['selected'],z['train'],z['cal'])
if __name__=='__main__':
 a=sys.argv[1];plan() if a=='plan' else model() if a=='fit' else run(a)
