"""Frozen controllers, stratified adversarial opening/state evaluation. No fit."""
from pathlib import Path
import os,sys,json,gzip,hashlib,random,collections as C,time,math,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
D=Path(__file__).resolve().parent; ROOT=D.parents[2]; P=D.parent/'quartz_origin94_frg_20261130'
sys.path.insert(0,str(P))
from paths94 import sha,read,T as T94,family as family7
from common94 import setup as nn_setup,search as nn_search,load_eval,outcome
from bridge92 import SequentialResident
import rapfi94 as rf
T=ROOT.parent/'quartz_adversarial94_run_20261130'
STRATA=('center_open','edge_open','quiet_mid','quiet_late','win_now','must_block','own_fork','opponent_fork')
BASE='49bcdb61d66e0129dd45611632a518ee325ca705'
def dump(p,z):
 assert not p.exists(),p
 p.write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
@lru_cache(None)
def masks(n,k):
 return tuple(sum(1<<((r+i*dr)*n+c+i*dc) for i in range(k)) for r in range(n) for c in range(n) for dr,dc in ((0,1),(1,0),(1,1),(1,-1)) if 0<=r+(k-1)*dr<n and 0<=c+(k-1)*dc<n)
def bb(h):
 return sum(1<<a for a in h[::2]),sum(1<<a for a in h[1::2])
def terminal(h,n,k):
 a,b=bb(h)
 if any(a&w==w for w in masks(n,k)):return 1
 if any(b&w==w for w in masks(n,k)):return -1
 return 0 if len(h)==n*n else None
def threats(a,b,n,k):
 win=set();near=C.defaultdict(set)
 for w in masks(n,k):
  if w&b:continue
  miss=w&~a
  if miss.bit_count()==1:win.add(miss.bit_length()-1)
  elif miss.bit_count()==2:
   x=miss&-miss;y=miss^x;i=x.bit_length()-1;j=y.bit_length()-1
   near[i].add(j);near[j].add(i)
 return sorted(win),sorted(i for i,js in near.items() if len(js|win)>=2 and i not in win)
def features(h,n,k):
 a,b=bb(h)
 if len(h)%2:a,b=b,a
 w,f=threats(a,b,n,k);v,g=threats(b,a,n,k)
 return dict(own_win=w,opp_win=v,own_fork=f if not w and not v else [],opp_fork=g if not w and not v else [])
def classify(h,n,k):
 z=features(h,n,k)
 if z['own_win']:return 'win_now',z
 if len(z['opp_win'])==1:return 'must_block',z
 if z['opp_win']:return 'double_loss',z
 if z['own_fork']:return 'own_fork',z
 if z['opp_fork']:return 'opponent_fork',z
 return 'quiet',z
def canon(h,n):
 res=[]
 for t in range(8):
  v=[]
  for x in h:
   r,c=divmod(x,n)
   if t>=4:c=n-1-c
   for _ in range(t%4):r,c=c,n-1-r
   v.append(r*n+c)
  res.append(tuple(sorted(v[::2])+sorted(v[1::2])))
 return min(res)
def make_plan():
 T.mkdir(exist_ok=False)
 nn=read(P/'PLAN94.json');rp=rf.setup()
 prior7=set()
 for f in nn['prior_locks']:
  for j in read(ROOT/f).get('jobs',[]):
   h=j.get('opening') if isinstance(j,dict) else None
   if isinstance(h,list) and len(h)==4 and all(type(x)==int and 0<=x<49 for x in h):prior7.add(family7(h))
 prior7.update(family7(j['opening']) for j in nn['jobs'])
 prior15,_=rf.e.historical();prior15.update(j['family'] for j in rf.e.read('PLAN.json')['jobs'])
 for f in sorted(D.parent.glob('*/RAPFI_PLAN*.json')):
  prior15.update(j['family'] for j in read(f).get('jobs',[]) if isinstance(j.get('family'),str))
 rng=random.Random(202611309499);jobs={};attempts={}
 for lane,n,k,N,prefix,prior in [('NN',7,4,8,4,prior7),('RAPFI',15,5,6,6,prior15)]:
  js=[];counts={};full=set()
  for st in STRATA:
   got=0;tries=0
   while got<N and tries<100000:
    tries+=1
    if st=='center_open':
     cells=[r*n+c for r in range(n//2-2,n//2+3) for c in range(n//2-2,n//2+3)];L=prefix
    elif st=='edge_open':
     cells=[r*n+c for r in range(n) for c in range(n) if min(r,c,n-1-r,n-1-c)<=1];L=prefix
    else:
     L=rng.randrange(20,33) if n==7 and st=='quiet_late' else rng.randrange(34,57) if st=='quiet_late' else rng.randrange(8,21) if n==7 else rng.randrange(12,35)
     if rng.random()<.55:
      # Fixed geometry mixture, no engine-dependent admission.
      rr=rng.randrange(n);cc=rng.randrange(n);rad=3 if n==7 else 4
      cells=[r*n+c for r in range(max(0,rr-rad),min(n,rr+rad+1)) for c in range(max(0,cc-rad),min(n,cc+rad+1))]
      if len(cells)<L:continue
     else:cells=list(range(n*n))
    h=rng.sample(cells,L)
    if terminal(h,n,k) is not None:continue
    label,z=classify(h,n,k)
    if st in ('center_open','edge_open','quiet_mid','quiet_late'):
     if label!='quiet':continue
    elif label!=st:continue
    f=family7(h[:prefix]) if n==7 else rf.e.family(h[:prefix])
    fullkey=canon(h,n)
    if f in prior or fullkey in full:continue
    prior.add(f);full.add(fullkey);got+=1
    # Root tactical target independent of evaluator. Opponent fork is a challenge, not solved loss.
    js.append(dict(id=len(js),stratum=st,opening=h,family=list(f) if n==7 else f,root_features=z,seed=rng.randrange(2**63)))
   counts[st]=dict(admitted=got,tries=tries);assert got==N,(lane,st,counts[st])
  jobs[lane]=js;attempts[lane]=counts
 z=dict(base=BASE,source=sha(D/'benchmark.py'),nn_binary=nn['frozen_binary'],rapfi_binary=rp['binary_sha256'],nn_model=sha(P/'MODEL94.json'),rapfi_model=sha(P/'RAPFI_MODEL94.json'),models=nn['models'],rapfi_assets=rp['assets'],jobs=jobs,attempts=attempts,seeds=[41,101,211],workers=5,scope='engine-blind deliberately enriched stress distributions; 8 strata, independent opening prefix families, both role assignments plus B/B counterfactual; Q96 secondary strength control in Rapfi; matched-root B96/Q96 cap diagnostic; no fit or policy mutation; not population estimates or P2')
 dump(D/'PLAN.json',z);print('PLAN',attempts,flush=True)
def validate_plan():
 p=read(D/'PLAN.json');assert p['source']==sha(D/'benchmark.py')
 assert sha(T94/'mcts_frozen93')==p['nn_binary'] and sha(P/'MODEL94.json')==p['nn_model'] and sha(P/'RAPFI_MODEL94.json')==p['rapfi_model']
 for z in p['models'].values():assert sha(z['path'])==z['sha256']
 for z in p['rapfi_assets']:assert sha(z['path'])==z['sha256']
 return p
def root_nn(s,h,name,seed,ctx):
 r=nn_search(s,h,name,seed,ctx)
 return dict(move=r['played'],nn=r['actual_nn'],visits=r['visits'],kind=r['kind'],proof=r.get('proof'),cpu_ns=r['cpu_ns'],wall_ns=r['wall_ns'],receipt=r)
def root_r(s,h,name,j):
 if name in ('Q64','Q96'):
  r=rf.execute(s,h.copy(),j,True,name)
 elif name in ('B128','B96'):
  # B96 is valid native K36, unlike B64. B128 is the historical comparator.
  q=dict(cmd='research_rapfi_k36',history=h.copy(),seed=rf.e.seed(j,len(h)),cap=int(name[1:]),horizons=None,lock=False,trace=False)
  t=time.perf_counter_ns();c=time.process_time_ns();a=s.request(q);cpu=time.process_time_ns()-c+sum(a['cpu_ns']);wall=time.perf_counter_ns()-t
  rf.verify(a,q)
  r=dict(move=a['best'],nn=a['NN_calls'],visits=a['visits'],cpu_ns=cpu,wall_ns=wall,receipt=a,request=q)
 else:raise ValueError(name)
 assert r['receipt']['history']==h
 return dict(move=r['move'],nn=r['nn'],visits=r['visits'],kind=r['receipt']['cause'],proof=r['receipt']['proof']['kind'],cpu_ns=r['cpu_ns'],wall_ns=r['wall_ns'],receipt=r['receipt'])
def play(h,j,color,q,b,root,n,k):
 h=h.copy();rows=[]
 while terminal(h,n,k) is None:
  side=1-2*(len(h)%2);name=q if side==color else b;r=root(h,name)
  assert r['move'] not in h and 0<=r['move']<n*n and r['receipt']['history']==h
  rows.append(dict(r,player=side,ply=len(h),policy=name))
  h.append(r['move'])
 w=terminal(h,n,k);assert w is not None
 return dict(color=color,q=q,b=b,winner=w,history=h,rows=rows,nn=sum(r['nn'] for r in rows))
def worker(arg):
 lane,seed,shard,js=arg;p=validate_plan();path=T/f'{lane}_{seed}_{shard}.jsonl.gz';assert not path.exists()
 if lane=='NN':
  ctx=nn_setup();ev=load_eval(seed);s=SequentialResident(ev,bin=T94/'mcts_frozen93');root=lambda h,a:root_nn(s,h,a,seed,ctx)
  qnames=('COMPACT_GEOM',);b='B32';n,k=7,4
 else:
  rp=rf.setup();assert sha(rp['binary'])==p['rapfi_binary'];s=rf.Server(rp['binary']);qnames=('Q64','Q96');b='B128';n,k=15,5
 ct=C.Counter()
 with s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in js:
   if lane=='RAPFI':root=lambda h,a:root_r(s,h,a,j)
   h=j['opening'];side=1-2*(len(h)%2);arms=[(b,side)]+[(a,c) for a in qnames for c in (side,-side)]
   random.Random(j['seed']+seed).shuffle(arms)
   games={}
   for a,c in arms:
    g=play(h,j,c,a,b,root,n,k);games[a+':'+str(c)]=g;ct['games']+=1;ct['rows']+=len(g['rows']);ct['calls']+=g['nn']
   extra={}
   if lane=='RAPFI':
    extra['B96']=root(h,'B96');ct['calls']+=extra['B96']['nn'];ct['diagnostic_roots']+=1
   f.write(json.dumps(dict(job=j,seed=seed,games=games,extra=extra),separators=(',',':'),allow_nan=False,default=lambda x:x.item())+'\n');f.flush();ct['episodes']+=1
   if ct['episodes']%6==0:print(lane,seed,shard,dict(ct),flush=True)
  if lane=='NN':assert ev.rows==s.checked==ct['calls']
 print('DONE',lane,seed,shard,dict(ct),flush=True)
 return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def run(lane):
 p=validate_plan();js=p['jobs'][lane];seeds=p['seeds'] if lane=='NN' else [0];ns=2 if lane=='NN' else 4
 args=[(lane,s,i,js[i::ns]) for s in seeds for i in range(ns)]
 with ProcessPoolExecutor(max_workers=4 if lane=='NN' else 3,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 c=C.Counter()
 for x in fs:c.update(x['counts'])
 dump(T/f'{lane}_LOCK.json',dict(plan=sha(D/'PLAN.json'),source=sha(D/'benchmark.py'),files=fs,counts=dict(c)));print('COMPLETE',lane,dict(c),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='plan':make_plan()
 else:run(sys.argv[1])
