"""Actual low-budget cap table selected by the existing resident probe bin, no replay online."""
from paths88 import D,T,ROOT,P87,read,sha
from rapfi87 import e,native,PRICE
import collections as C,random,json,gzip,sys,time,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
CAPS=(64,80,96)
ARMS=('Q64','Q80','Q96','ADAPT','HEDGE','SELECT')
def plan():
 prior,locks=e.historical();prior.update(j['family'] for j in e.read('PLAN.json')['jobs'])
 for path in sorted(D.parent.glob('*/RAPFI_PLAN*.json')):
  if path.parent==D:continue
  js=read(path).get('jobs',[]);n=len(prior);prior.update(j['family'] for j in js if isinstance(j.get('family'),str))
  if len(prior)>n:locks.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),added=len(prior)-n))
 n=len(prior);rng=random.Random(202611298804);jobs=[]
 for sp,N in [('TRAIN',24),('CAL',12),('ARENA',32)]:
  for i in range(N):
   while True:
    x,y=rng.randrange(4,11),rng.randrange(4,11);h=rng.sample([15*r+c for r in range(x-2,x+3) for c in range(y-2,y+3)],6);f=e.family(h)
    if f not in prior:break
   prior.add(f);jobs.append(dict(id=len(jobs),split=sp,family=f,opening=h,seed=rng.randrange(2**63),color_order=rng.sample([1,-1],2),arm_order=rng.sample(list(ARMS),len(ARMS))))
 p=read(P87/'RAPFI_PLAN87.json');binary=T/'mcts_rapfi88'
 z=dict(jobs=jobs,prior_families=n,prior_locks=locks,assets=p['assets'],bridge=p['bridge'],bridge_sha256=p['bridge_sha256'],binary=str(binary),binary_sha256=sha(binary),old_binary=p['binary_sha256'],price=PRICE,scan_max=40,workers=2,hedge=[96]*4+[64]*4,scope='opt-in K48 cap64 and resident probe-bin horizon table; fixed80/96 unchanged; common B128')
 (D/'RAPFI_PLAN88.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('plan',len(jobs),n,flush=True)
def setup():
 p=read(D/'RAPFI_PLAN88.json');assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256'] and sha(T/'mcts_rapfi84')==p['old_binary']
 for a in p['assets']:assert sha(a['path'])==a['sha256']
 e.BIN=T/'mcts_rapfi88';return p
class Server(e.Server):
 def request(self,q):
  if q.get('cmd')=='research_rapfi_k48' and q.get('cap')==64:q=dict(q,budget88=True)
  return super().request(q)
def search(s,h,j,q,cap):
 seed=e.seed(j,len(h));_,side,w=e.replay(h,'freestyle');assert w is None
 if not q or type(cap)==int:
  r=native.rsearch(e,s,h,seed,q,cap if q else 128)
 else:
  req=dict(cmd='research_rapfi_k48',history=h,seed=seed,cap=None,horizons=list(cap),lock=True,trace=False,budget88=True)
  t=time.perf_counter_ns();c=time.process_time_ns();a=s.request(req);assert 'error' not in a,a
  assert a['history']==h and a['seed']==seed
  if a['cause']=='PARTIAL47':assert a['cap']==256 and a['NN_calls']==a['visits']==0 and a['partial']['cert']==a['best']
  else:
   z=dict(a)
   if a['original_move'] is not None:z['best']=a['original_move']
   e.check(z,dict(req,cmd='research_rapfi_k36'))
  gate=a['proof']['gate'];part=a.get('partial');orig=a.get('original_move');v=e.votes(a['result']) or []
  r=dict(selected_cap=a['cap'],move=a['best'],nn=a['NN_calls'],visits=a['visits'],kind='CERTIFICATE' if gate is not None else a['cause'],votes=v,gate=gate,certificate_checks=a.get('certificate_checks',0),native=None,partial=part,original_move=orig,replacement=a.get('replacement',False))
  if a['cause']!='PARTIAL47':
   z=dict(a)
   if orig is not None:z['best']=orig
   r['native']=e.small(z)
  if r['nn']>0:assert r['selected_cap']==cap[r['native']['bin']]
  r.update(cpu_ns=time.process_time_ns()-c+sum(a['cpu_ns']),wall_ns=time.perf_counter_ns()-t)
 r.update(role='Q' if q else 'B',player=side,ply=len(h),budget88=cap if q else 128);assert r['move'] not in h
 return r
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
  q=side==color;r=search(s,h,j,q,96);rr.append(r)
  if q and r['nn']>0:
   caps={'96':r,**{str(k):search(s,h,j,True,k) for k in (64,80)}}
   bin=r['native']['bin']
   for z in caps.values():
    assert z['native']['bin']==bin and z['native']['probe_votes']==r['native']['probe_votes'] and z['native']['probe_nn']==r['native']['probe_nn'] and z['partial']['bounds']==r['partial']['bounds']
   cont={str(a):continuation(s,h,a,j,color) for a in sorted({v['move'] for v in caps.values()})}
   a0=cont[str(r['move'])];delta={}
   for k,v in caps.items():
    z=cont[str(v['move'])];delta[k]=[z['payoff']-a0['payoff'],z['actor_nn']-a0['actor_nn']+v['nn']-r['nn']]
   pair=dict(history=h.copy(),bin=bin,caps=caps,cont=cont,delta=delta,physical=caps['64']['nn']+caps['80']['nn']+sum(z['nn'] for z in cont.values()));break
  h.append(r['move'])
 return dict(job=j,color=color,screen=rr,pair=pair)
def history():
 out=[];locks={}
 for sp in ('TRAIN','CAL'):
  for f in read(P87/f'RAPFI_{sp}_LOCK.json')['files']:
   path=P87/f['file'];assert sha(path)==f['sha256'];locks[str(path.relative_to(ROOT))]=f['sha256']
   for ep in e.raw(path):
    z=ep['pair']
    if z:out.append((870000+ep['job']['id'],z['r96']['native']['bin'],z['delta']))
 assert len(out)==54
 return out,locks
def fit_cat(rs):
 # Family-normalized empirical Bayes payoff category and signed cost, shrink by bin.
 ct=C.Counter(i for i,b,z in rs);g=C.Counter();f=C.Counter();cells={}
 for i,b,(d,c) in rs:
  assert d in (-2,-1,0,1,2);w=1/ct[i];gg,ff=cells.setdefault(b,(C.Counter(),C.Counter()));g[d]+=w;f[d]+=w*c;gg[d]+=w;ff[d]+=w*c
 ar=lambda x:[float(x.get(d,0)) for d in (-2,-1,0,1,2)]
 return dict(n=ar(g),c=ar(f),cells={str(k):dict(n=ar(a),c=ar(b)) for k,(a,b) in cells.items()},pairs=len(rs))
def predict_cat(m,bin):
 g,f=m['n'],m['c'];l=m['cells'].get(str(bin),dict(n=[0.]*5,c=[0.]*5));outside=[max(0,a-b) for a,b in zip(g,l['n'])]
 pr=[(n+.1)/(sum(outside)+.5) for n in outside];p=[(n+2*v)/(sum(l['n'])+2) for n,v in zip(l['n'],pr)]
 c=[(v+2*(u-v)/(n+1))/(w+2) for u,v,n,w in zip(f,l['c'],outside,l['n'])]
 return sum(p*d for p,d in zip(p,(-2,-1,0,1,2))),sum(p*v for p,v in zip(p,c))
def fit_data(tr,ca,hist,p):
 assert tr and ca
 models={}
 for cap in (64,80):
  rs=[(i,z['bin'],z['delta'][str(cap)]) for i,z in tr]+(hist if cap==80 else [])
  models[str(cap)]=fit_cat(rs)
 table=[];pred={}
 for bin in range(8):
  scores={96:(0.,0.)}
  scores.update({cap:predict_cat(models[str(cap)],bin) for cap in (64,80)})
  valid=[k for k,(d,c) in scores.items() if d>=0]
  best=max(valid,key=lambda k:(scores[k][0]-PRICE*scores[k][1],-k));table.append(best);pred[str(bin)]={str(k):list(z) for k,z in scores.items()}
 def cap(a,b):return table[b] if a=='ADAPT' else p['hedge'][b] if a=='HEDGE' else int(a[1:])
 def stat(rs,a):
  v=[z['delta'][str(cap(a,z['bin']))] for i,z in rs];n=len(v);d=sum(x[0] for x in v)/n;c=sum(x[1] for x in v)/n
  return dict(n=n,d=d,c=c,net=d-PRICE*c,cap_hist=dict(C.Counter(str(cap(a,z['bin'])) for i,z in rs)))
 cal={a:stat(ca,a) for a in ARMS if a!='SELECT'}
 valid=[a for a,z in cal.items() if z['d']>=0 and z['net']>0]
 return dict(models=models,table=table,pred=pred,cal=cal,train={a:stat(tr,a) for a in cal},selected=max(valid,key=lambda a:cal[a]['net']) if valid else 'Q96',history=len(hist))
def play(s,j,color,arm,m,p):
 h=j['opening'].copy();rr=[];mode=m['selected'] if arm=='SELECT' else arm;cap=m['table'] if mode=='ADAPT' else p['hedge'] if mode=='HEDGE' else int(mode[1:])
 while True:
  _,side,w=e.replay(h,'freestyle')
  if w is not None:break
  r=search(s,h,j,side==color,cap);rr.append(r);h.append(r['move'])
 return dict(job=j,color=color,policy=arm,mode=mode,history=h,winner=w,score2=1+color*w,rows=rr,nn=sum(r['nn'] for r in rr))
def worker(arg):
 sp,i,js=arg;p=setup();path=T/f'RAPFI_{sp}_{i}.jsonl.gz';assert not path.exists();ct=C.Counter();m=read(D/'RAPFI_MODEL88.json') if sp=='ARENA' else None
 with Server(p['binary']) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in js:
   for c in j['color_order']:
    if m:
     ep={a:play(s,j,c,a,m,p) for a in j['arm_order']}
     for g in ep.values():ct['games']+=1;ct['moves']+=len(g['rows']);ct['nn']+=g['nn']
    else:
     ep=collect(s,j,c,p);ct['screen_nn']+=sum(r['nn'] for r in ep['screen']);ct['screen_moves']+=len(ep['screen'])
     if ep['pair']:
      z=ep['pair'];ct['pairs']+=1;ct['pair_nn']+=z['physical'];ct['continuations']+=len(z['cont'])
    f.write(json.dumps(ep,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 print('RAPFI',sp,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def run(sp):
 p=setup();js=[j for j in p['jobs'] if j['split']==sp]
 with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,[(sp,i,js[i::2]) for i in range(2)]))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['episodes']==len(js)*2
 (T/f'RAPFI_{sp}_LOCK.json').write_text(json.dumps(dict(files=fs,counts=dict(ct),plan=sha(D/'RAPFI_PLAN88.json'),source=sha(D/'rapfi88.py'),model=sha(D/'RAPFI_MODEL88.json') if sp=='ARENA' else None),indent=2,sort_keys=True)+'\n');print(sp,dict(ct),flush=True)
def pairs(sp,loc=T):
 l=read(loc/f'RAPFI_{sp}_LOCK.json');assert l['source']==sha(D/'rapfi88.py') and l['plan']==sha(D/'RAPFI_PLAN88.json');out=[]
 for f in l['files']:
  assert sha(loc/f['file'])==f['sha256']
  for ep in e.raw(loc/f['file']):
   if ep['pair']:out.append((ep['job']['id'],ep['pair']))
 return out
def fit_model():
 hist,locks=history();z=fit_data(pairs('TRAIN'),pairs('CAL'),hist,read(D/'RAPFI_PLAN88.json'));z.update(history_locks=locks,plan=sha(D/'RAPFI_PLAN88.json'),train_lock=sha(T/'RAPFI_TRAIN_LOCK.json'),cal_lock=sha(T/'RAPFI_CAL_LOCK.json'),price=PRICE)
 (D/'RAPFI_MODEL88.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('RAPFI FIT',z['selected'],'TABLE',z['table'],'TRAIN',z['train'],'CAL',z['cal'],flush=True)
if __name__=='__main__':
 a=sys.argv[1];plan() if a=='plan' else fit_model() if a=='fit' else run(a)
