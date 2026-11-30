"""Frozen same-evaluator arena and inherited discordance diagnosis."""
from paths95 import *
from live95 import *
from data95 import lines
from fit95 import getdata,fit_model
from common91 import cont as fixed_cont
import gzip,random,collections as C,statistics,copy,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
ABLAT=('O00','O01','O03','O04','O05','O06','M3')
BASE_ARMS=('COMPACT_GEOM','SAFE_PRIOR0','OPTIONS')
def fit_ablation(arg):
 a,rows,sp=arg;return a,fit_model(rows,sp)
def prepare():
 p,m,r=load();fit=read(D/'FIT95.json');rows=getdata()
 with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as ex:
  mods=dict(ex.map(fit_ablation,[(a,rows,fit['cv'][a]['spec']) for a in ABLAT]))
 dump(D/'ABLATIONS95.json',mods)
 dump(D/'ARENA_FREEZE95.json',dict(plan=sha(D/'PLAN95.json'),model=sha(D/'MODEL95.json'),ablations=sha(D/'ABLATIONS95.json'),source=sha(Path(__file__)),live=sha(D/'live95.py'),nn_arms=list(BASE_ARMS+ABLAT),rapfi_arms=['Q64','Q96','OPTIONS'],workers=5,nn_shards_per_seed=2,rapfi_shards=2,scope='all actual comparisons fixed before first arena game; B32/B32 or B128/B128 mirror once per family/checkpoint for both seats; secondary ablations for future proposal weights, no current holdout selection'))
 print('FROZEN_ARENA',sha(D/'ARENA_FREEZE95.json'),flush=True)
def check():
 p,m,r=load();z=read(D/'ARENA_FREEZE95.json');assert z['plan']==sha(D/'PLAN95.json') and z['model']==sha(D/'MODEL95.json') and z['ablations']==sha(D/'ABLATIONS95.json') and z['source']==sha(Path(__file__)) and z['live']==sha(D/'live95.py')
 return p,m,r,z,read(D/'ABLATIONS95.json')
def nnworker(seed,i):
 p,m,r,z,mods=check();ev=load_eval(seed);ctx=nn_setup();ct=C.Counter();path=RUN/f'NN_{seed}_{i}.jsonl.gz';assert not path.exists()
 with SequentialResident(ev,bin=NATIVE) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in p['nn'][i::2]:
   a=[('B32',1)]+[(arm,c) for arm in z['nn_arms'] for c in j['color_order']]
   random.Random(202611309507+seed*100+j['id']).shuffle(a)
   for arm,c in a:
    v=dict(m,nn=mods[arm]) if arm in mods else m
    g=nn_game(s,j,seed,c,'OPTIONS' if arm in mods else arm,ctx,v)
    if arm in mods:
     g['arm']=arm
     for x in g['rows']:
      if x['arm']=='OPTIONS':x['arm']=arm
    f.write(json.dumps(g,separators=(',',':'),allow_nan=False)+'\n');ct.update(games=1,calls=sum(x['calls'] for x in g['rows']),moves=len(g['rows']))
   f.flush();ct['families']+=1
  assert ev.rows==s.checked==ct['calls']
 print('NN',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct),lane='NN',seed=seed,shard=i)
def rapworker(i):
 p,m,r,z,_=check();ct=C.Counter();path=RUN/f'RAPFI_{i}.jsonl.gz';assert not path.exists()
 with safe.Server(r['binary']) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in p['rapfi'][i::2]:
   a=[('B128',1)]+[(arm,c) for arm in z['rapfi_arms'] for c in j['color_order']]
   random.Random(j['seed']+95).shuffle(a)
   for arm,c in a:
    g=rap_game(s,j,c,arm,m);f.write(json.dumps(g,separators=(',',':'),allow_nan=False)+'\n')
    ct.update(games=1,calls=sum(x['calls'] for x in g['rows']),moves=len(g['rows']))
   f.flush();ct['families']+=1
 print('RAPFI',i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct),lane='RAPFI',shard=i)
def diagnostic():
 p,m,r,z,_=check();base=D.parent/'quartz_multigame_decomp_20261130/evidence/native7'
 src=base/'root.jsonl.gz';raw=gzip.decompress(src.read_bytes());assert hashlib.sha256(raw).hexdigest()==read(base/'root_LOCK.json')['raw']
 rows=[x for x in map(json.loads,raw.splitlines()) if x['arms']['SAFE_PRIOR0']['move']!=x['arms']['COMPACT_GEOM']['move']]
 assert len(rows)==12
 ev=load_eval(101);ctx=nn_setup();path=RUN/'DISCORD12.jsonl.gz';assert not path.exists();ct=C.Counter()
 with SequentialResident(ev,bin=NATIVE) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for x in rows:
   h=x['job']['h'];color=1-2*(len(h)%2);out={}
   for a in ('SAFE_PRIOR0','COMPACT_GEOM'):
    move=x['arms'][a]['move'];g=fixed_cont(s,ev,h,move,'GEOM',101,ctx)
    b=nn_game(s,dict(opening=h+[move]),101,color,'B32',ctx,m)
    assert g['forced']==move and g['color']==color
    out[a]=dict(move=move,GEOM=g,B32=b)
    ct.update(games=2,calls=g['nn']+sum(v['calls'] for v in b['rows']),moves=len(g['rows'])+len(b['rows']))
   f.write(json.dumps(dict(job=x['job'],color=color,arms=out),separators=(',',':'),allow_nan=False)+'\n');f.flush();ct['roots']+=1
  assert ev.rows==s.checked==ct['calls']
 print('DISCORD12',dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct),lane='DIAG')
def worker(a):
 if a[0]=='NN':return nnworker(*a[1:])
 if a[0]=='RAPFI':return rapworker(*a[1:])
 return diagnostic()
def run():
 p,m,r,z,mods=check();args=[('NN',seed,i) for seed in sorted(map(int,p['models'])) for i in range(2)]
 # Put both Rapfi and NN tasks into the initial worker pool.
 args=[('RAPFI',0),*args[:2],('RAPFI',1),*args[2:],('DIAG',)]
 with ProcessPoolExecutor(max_workers=z['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert sum(x['counts']['games'] for x in fs if x['lane']=='NN')==24*3*(1+2*len(z['nn_arms']))
 assert sum(x['counts']['games'] for x in fs if x['lane']=='RAPFI')==12*(1+2*len(z['rapfi_arms']))
 dump(RUN/'ARENA_LOCK.json',dict(files=fs,counts=dict(ct),freeze=sha(D/'ARENA_FREEZE95.json'),source=sha(Path(__file__))))
 print('ARENA_COMPLETE',dict(ct),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 elif sys.argv[1]=='run':run()
 else:raise ValueError(sys.argv[1])
