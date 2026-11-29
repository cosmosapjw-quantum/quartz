"""Separate Rapfi low-cap policy: pre-board budget choice, actual Q80/Q96, common B128."""
from paths87 import D,T,ROOT,P86,read,sha
from rapfi86 import e,native,PRICE,continuation,search
from policy83 import fit,predict
import collections as C,random,json,gzip,sys,math,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def plan():
 prior,locks=e.historical();prior.update(j['family'] for j in e.read('PLAN.json')['jobs'])
 for path in sorted(D.parent.glob('*/RAPFI_PLAN*.json')):
  if path.parent==D:continue
  js=read(path).get('jobs',[]);n=len(prior);prior.update(j['family'] for j in js if isinstance(j.get('family'),str))
  if len(prior)>n:locks.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),added=len(prior)-n))
 n=len(prior);rng=random.Random(202611298704);jobs=[]
 for sp,N in [('TRAIN',20),('CAL',8),('ARENA',12)]:
  for i in range(N):
   while True:
    x,y=rng.randrange(4,11),rng.randrange(4,11);h=rng.sample([15*r+c for r in range(x-2,x+3) for c in range(y-2,y+3)],6);f=e.family(h)
    if f not in prior:break
   prior.add(f);jobs.append(dict(id=len(jobs),split=sp,family=f,opening=h,seed=rng.randrange(2**63),color_order=rng.sample([1,-1],2),arm_order=rng.sample(['Q80','Q96','ADAPT','SELECT'],4)))
 p=read(P86/'RAPFI_PLAN86.json');binary=T/'mcts_rapfi84';z=dict(jobs=jobs,prior_families=n,prior_locks=locks,assets=p['assets'],bridge=p['bridge'],bridge_sha256=p['bridge_sha256'],binary=str(binary),binary_sha256=sha(binary),price=PRICE,scan_max=40,workers=2,scope='frozen K48 only accepts 80/96, not64; actual paired cap choices with Q96 continuation, board-only gate, B128 opponent')
 (D/'RAPFI_PLAN87.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('plan',len(jobs),n,flush=True)
def setup():
 p=read(D/'RAPFI_PLAN87.json');assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256']
 for a in p['assets']:assert sha(a['path'])==a['sha256']
 e.BIN=T/'mcts_rapfi84';return p
class Server(e.Server):
 last84=None
def x(h):
 # No evaluator or future visits. Position and adjacency features only.
 a,b=h[::2],h[1::2];own,opp=(a,b) if len(h)%2==0 else (b,a)
 def z(v):
  return [sum(abs(m//15-7)+abs(m%15-7) for m in v)/max(1,14*len(v)),sum(max(abs(m//15-n//15),abs(m%15-n%15))==1 for i,m in enumerate(v) for n in v[i+1:])/max(1,len(v)),sum(max(abs(m//15-n//15),abs(m%15-n%15))<=2 for i,m in enumerate(v) for n in v[i+1:])/max(1,len(v))]
 return [1.,len(h)/225,*z(own),*z(opp)]
def calc_pair(s,h,j,color,r96):
 r80=search(s,h,j,True,80)
 assert r80['selected_cap']==80 and r96['selected_cap']==96 and r80['partial'] is not None and r96['partial'] is not None
 assert r80['partial']['bounds']==r96['partial']['bounds'] and r80['partial']['cert']==r96['partial']['cert']
 c96=continuation(s,h,r96['move'],j,color);same=r80['move']==r96['move'];c80=c96 if same else continuation(s,h,r80['move'],j,color)
 d=c80['payoff']-c96['payoff'];f=c80['actor_nn']-c96['actor_nn'];c=r80['nn']-r96['nn']
 return dict(history=h.copy(),features=x(h),r80=r80,r96=r96,c80=c80,c96=c96,same=same,delta=[d,f+c],future=f,root=c,physical=r80['nn']+c96['nn']+(0 if same else c80['nn']))
def collect(s,j,color,p):
 h=j['opening'].copy();rr=[];pair=None
 while len(h)<=p['scan_max']:
  _,side,w=e.replay(h,'freestyle')
  if w is not None:break
  q=side==color;r=search(s,h,j,q,96);rr.append(r)
  if q and r['nn']>0:
   pair=calc_pair(s,h,j,color,r);break
  h.append(r['move'])
 return dict(job=j,color=color,screen=rr,pair=pair)
def gate(m,h):
 if m is None:return False
 u,_=predict(m,x(h));return u[0]>=0 and u[0]-PRICE*u[1]>0
def play(s,j,color,arm,m):
 h=j['opening'].copy();rr=[];mode=m['selected'] if arm=='SELECT' else arm
 while True:
  _,side,w=e.replay(h,'freestyle')
  if w is not None:break
  q=side==color;cap=80 if q and (mode=='Q80' or (mode=='ADAPT' and gate(m['model'],h))) else 96
  r=search(s,h,j,q,cap);r['budget87']=cap if q else 128;rr.append(r);h.append(r['move'])
 return dict(job=j,color=color,policy=arm,mode=mode,history=h,winner=w,score2=1+color*w,rows=rr,nn=sum(r['nn'] for r in rr))
def worker(arg):
 sp,i,js=arg;p=setup();path=T/f'RAPFI_{sp}_{i}.jsonl.gz';assert not path.exists();ct=C.Counter();m=read(D/'RAPFI_MODEL87.json') if sp=='ARENA' else None
 with Server(p['binary']) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in js:
   for c in j['color_order']:
    if m:
     ep={a:play(s,j,c,a,m) for a in j['arm_order']}
     for g in ep.values():ct['games']+=1;ct['moves']+=len(g['rows']);ct['nn']+=g['nn']
    else:
     ep=collect(s,j,c,p);ct['screen_nn']+=sum(r['nn'] for r in ep['screen']);ct['screen_moves']+=len(ep['screen'])
     if ep['pair']:
      z=ep['pair'];ct['pairs']+=1;ct['pair_nn']+=z['physical'];ct['continuations']+=1+int(not z['same'])
    f.write(json.dumps(ep,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 print('RAPFI',sp,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def run(sp):
 p=setup();js=[j for j in p['jobs'] if j['split']==sp]
 with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,[(sp,i,js[i::2]) for i in range(2)]))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['episodes']==len(js)*2
 (T/f'RAPFI_{sp}_LOCK.json').write_text(json.dumps(dict(files=fs,counts=dict(ct),plan=sha(D/'RAPFI_PLAN87.json'),source=sha(D/'rapfi87.py'),model=sha(D/'RAPFI_MODEL87.json') if sp=='ARENA' else None),indent=2,sort_keys=True)+'\n');print(sp,dict(ct),flush=True)
def pairs(sp,loc=T):
 l=read(loc/f'RAPFI_{sp}_LOCK.json');assert l['source']==sha(D/'rapfi87.py') and l['plan']==sha(D/'RAPFI_PLAN87.json');out=[]
 for f in l['files']:
  assert sha(loc/f['file'])==f['sha256']
  for ep in e.raw(loc/f['file']):
   if ep['pair']:out.append((ep['job']['id'],ep['pair']))
 return out
def fit_data(tr,ca):
 assert tr and ca;ct=C.Counter(i for i,z in tr);model=fit([(z['features'],z['delta'],1/ct[i]) for i,z in tr],['RAPFI_BOARD'])
 def stat(rs,a):
  v=[z['delta'] if a=='Q80' or (a=='ADAPT' and gate(model,z['history'])) else [0,0] for i,z in rs];n=len(v)
  d=sum(x[0] for x in v)/n;c=sum(x[1] for x in v)/n
  return dict(n=n,d=d,c=c,net=d-PRICE*c,low=sum(a=='Q80' or (a=='ADAPT' and gate(model,z['history'])) for i,z in rs))
 cal={a:stat(ca,a) for a in ('Q80','Q96','ADAPT')};valid=[a for a,z in cal.items() if z['d']>=0 and z['net']>0]
 return dict(model=model,cal=cal,train={a:stat(tr,a) for a in cal},selected=max(valid,key=lambda a:cal[a]['net']) if valid else 'Q96')
def fit_model():
 z=fit_data(pairs('TRAIN'),pairs('CAL'));z.update(plan=sha(D/'RAPFI_PLAN87.json'),train_lock=sha(T/'RAPFI_TRAIN_LOCK.json'),cal_lock=sha(T/'RAPFI_CAL_LOCK.json'),price=PRICE)
 (D/'RAPFI_MODEL87.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('RAPFI FIT',z['selected'],z['train'],z['cal'],flush=True)
if __name__=='__main__':
 a=sys.argv[1];plan() if a=='plan' else fit_model() if a=='fit' else run(a)
