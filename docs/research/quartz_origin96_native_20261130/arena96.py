"""Frozen fresh-family same-evaluator games, including native/reference pairs."""
from paths96 import *
from native96 import *
import hurdle96
import gzip,random,collections as C,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
NN_NATIVE={'M3_NATIVE':'M3','O02_NATIVE':'O02','MUT0':'MUT0','MUT1':'MUT1'}
NN_REF={'M3_REF':'M3','O02_REF':'O02'}
def load():
 p=read(D/'PLAN96.json');mods=read(D/'MODELS96.json');pp,m,rp=old.load()
 assert p['nn_reference_binary']==sha(old.NATIVE)
 assert p['rapfi_binary']==rp['binary_sha256']
 assert p['models']==pp['models'] and p['rapfi_assets']==pp['rapfi_assets']
 assert sha(NATIVE96)==read(D/'BINARY96.json')['sha256']
 assert sha(P95/'MODEL95.json')==p['parent_model'] and sha(P95/'ABLATIONS95.json')==p['parent_ablations']
 h=read(D/'HURDLE96.json')['model']
 return p,mods,m,rp,h
def freeze():
 p,mods,m,rp,h=load()
 dump(D/'ARENA_FREEZE96.json',dict(
  source=sha(Path(__file__)),native=sha(D/'native96.py'),hurdle_source=sha(D/'hurdle96.py'),
  plan=sha(D/'PLAN96.json'),models=sha(D/'MODELS96.json'),projected=sha(D/'PROJECTED96.json'),
  binary=sha(NATIVE96),reference=sha(old.NATIVE),hurdle=sha(D/'HURDLE96.json'),parity=sha(D/'PARITY_LOCK.json'),
  nn_arms=p['nn_arms'],rapfi_arms=p['rapfi_arms'],workers=6,
  scope='fresh family paired colors; 32 NN families × 3 checkpoints, 16 Rapfi ARENA families; independent evaluator identity; same-policy Python/native full-game differential; audit snapshots disabled for timing; B/B mirror measured once'))
def check():
 p,mods,m,rp,h=load();z=read(D/'ARENA_FREEZE96.json')
 for k,f in [('source',Path(__file__)),('native',D/'native96.py'),('hurdle_source',D/'hurdle96.py'),('plan',D/'PLAN96.json'),('models',D/'MODELS96.json'),('projected',D/'PROJECTED96.json'),('binary',NATIVE96),('reference',old.NATIVE),('hurdle',D/'HURDLE96.json'),('parity',D/'PARITY_LOCK.json')]:
  assert z[k]==sha(f),(k,f)
 assert z['nn_arms']==p['nn_arms'] and z['rapfi_arms']==p['rapfi_arms']
 return p,mods,m,rp,h,z
def nn_move(s,ref,h,arm,seed,ctx,m,mods):
 if arm in NN_NATIVE:
  name=NN_NATIVE[arm];r=s.option96(h,seed,name,ctx,mods[name],False)
  return dict(move=r['move'],calls=r['actual_nn'],visits=r['visits'],cap=r['cap'],route=r['kind'],arm=arm,history=h.copy(),cpu_ns=r['cpu_ns'],wall_ns=r['wall_ns'],trace=r.get('options96',{}).get('trace',[]),receipt=r)
 elif arm in NN_REF:
  name=NN_REF[arm];r=old.nn_move(ref,h,'OPTIONS',seed,ctx,dict(m,nn=mods[name]));r['arm']=arm;return r
 return old.nn_move(ref,h,arm,seed,ctx,m)
def nn_game(s,ref,j,seed,color,arm,ctx,m,mods):
 h=j['opening'].copy();rows=[];n=s.ev.rows
 while old.outcome(h) is None:
  p=1-2*(len(h)%2);a=arm if p==color else 'B32'
  r=nn_move(s,ref,h,a,seed,ctx,m,mods);r['side']=p
  assert r['history']==h and r['move'] not in h
  rows.append(r);h.append(r['move'])
 w=old.outcome(h);assert sum(x['calls'] for x in rows)==s.ev.rows-n
 return dict(job=j,seed=seed,color=color,arm=arm,history=h,winner=w,rows=rows)
def rap_move(s,h,j,arm,m,hm):
 if arm=='HURDLE96':
  old.safe.gate=hurdle96.gate
  z=old.safe.execute(s,h,j,True,'PROBE_LEARN',hm)
  assert z['request']['history']==h==z['receipt']['history']
  return dict(move=z['move'],calls=z['nn'],visits=z['visits'],arm=arm,history=h.copy(),side=z['player'],route=z['receipt']['cause'],cpu_ns=z['cpu_ns'],wall_ns=z['wall_ns'],probe=z['probe94'],receipt=z['receipt'],request=z['request'])
 r=old.rap_move(s,h,j,'OPTIONS' if arm=='OPTIONS95' else arm,m);r['arm']=arm;return r
def rap_game(s,j,color,arm,m,hm):
 h=j['opening'].copy();rr=[]
 while True:
  _,side,w=old.rf.e.replay(h,'freestyle')
  if w is not None:break
  a=arm if side==color else 'B128';r=rap_move(s,h,j,a,m,hm)
  assert r['side']==side and r['move'] not in h and r['history']==h
  rr.append(r);h.append(r['move'])
 return dict(job=j,color=color,arm=arm,history=h,winner=w,rows=rr)
def nnworker(seed,i):
 p,mods,m,rp,hm,z=check();ev=old.load_eval(seed);ctx=old.nn_setup();ct=C.Counter()
 path=RUN/f'NN_{seed}_{i}.jsonl.gz';assert not path.exists()
 with Resident96(ev,bin=NATIVE96) as s,old.SequentialResident(ev,bin=old.NATIVE) as ref,gzip.open(path,'wt',compresslevel=3) as f:
  for j in p['nn'][i::2]:
   arms=[('B32',1)]+[(a,c) for a in z['nn_arms'] for c in j['color_order']]
   random.Random(202611309607+seed*100+j['id']).shuffle(arms)
   for a,c in arms:
    g=nn_game(s,ref,j,seed,c,a,ctx,m,mods)
    f.write(json.dumps(g,separators=(',',':'),allow_nan=False)+'\n')
    ct.update(games=1,calls=sum(r['calls'] for r in g['rows']),moves=len(g['rows']))
   f.flush();ct['families']+=1
  assert ev.rows==s.checked+ref.checked==ct['calls']
 print('NN',seed,i,dict(ct),flush=True)
 return dict(file=path.name,sha256=sha(path),counts=dict(ct),lane='NN',seed=seed,shard=i)
def rapworker(i):
 p,mods,m,rp,hm,z=check();ct=C.Counter();path=RUN/f'RAPFI_{i}.jsonl.gz';assert not path.exists()
 with old.safe.Server(rp['binary']) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in [j for j in p['rapfi'] if j['split']=='ARENA'][i::2]:
   arms=[('B128',1)]+[(a,c) for a in z['rapfi_arms'] for c in j['color_order']]
   random.Random(j['seed']+96).shuffle(arms)
   for a,c in arms:
    g=rap_game(s,j,c,a,m,hm);f.write(json.dumps(g,separators=(',',':'),allow_nan=False)+'\n')
    ct.update(games=1,calls=sum(r['calls'] for r in g['rows']),moves=len(g['rows']))
   f.flush();ct['families']+=1
 print('RAPFI',i,dict(ct),flush=True)
 return dict(file=path.name,sha256=sha(path),counts=dict(ct),lane='RAPFI',shard=i)
def worker(arg):
 return nnworker(*arg[1:]) if arg[0]=='NN' else rapworker(*arg[1:])
def run():
 p,mods,m,rp,hm,z=check();ns=sorted(map(int,p['models']))
 args=[('RAPFI',0),('RAPFI',1)]+[('NN',seed,i) for seed in ns for i in range(2)]
 with ProcessPoolExecutor(max_workers=z['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert sum(x['counts']['games'] for x in fs if x['lane']=='NN')==len(p['nn'])*len(ns)*(1+2*len(z['nn_arms']))
 assert sum(x['counts']['games'] for x in fs if x['lane']=='RAPFI')==16*(1+2*len(z['rapfi_arms']))
 dump(RUN/'ARENA_LOCK.json',dict(files=fs,counts=dict(ct),freeze=sha(D/'ARENA_FREEZE96.json'),source=sha(Path(__file__))))
 print('ARENA_COMPLETE',dict(ct),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='freeze':freeze()
 elif sys.argv[1]=='run':run()
 else:raise ValueError(sys.argv[1])
