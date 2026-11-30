"""Frozen same-evaluator arena. Baseline/reference assets and family split locked."""
from paths97 import *
from native97 import *
import arena96 as prev,hurdle97
import gzip,random,collections as C,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def load():
 p=read(D/'PLAN97.json');p96,mods96,m,rp,hm96=prev.load();mods=read(D/'MODELS97.json');hm=read(D/'HURDLE97.json')
 assert p['models']==p96['models'] and p['rapfi_assets']==p96['rapfi_assets'] and p['rapfi_binary']==rp['binary_sha256']
 assert sha(NATIVE97)==read(D/'BINARY97.json')['sha256'] and sha(prev.NATIVE96)==read(P96/'BINARY96.json')['sha256']
 assert sha(P96/'PLAN96.json')==p['parent_plan'] and sha(P96/'BINARY96.json')==p['parent_native']
 assert hm['h96_static'] and all(v['gain']<=0 for v in hm96['cells'].values())
 return p,mods96,mods,m,rp,hm
def freeze():
 p,*_=load()
 files={'plan':D/'PLAN97.json','models':D/'MODELS97.json','projected':D/'PROJECTED97.json','binary':NATIVE97,'native96':prev.NATIVE96,'reference':old.NATIVE,'hurdle':D/'HURDLE97.json','parity':D/'PARITY97.json','source':Path(__file__),'native_source':D/'native97.py','policy':D/'policy97.py','hurdle_source':D/'hurdle97.py'}
 dump(D/'ARENA_FREEZE97.json',dict(files={k:dict(path=str(f),sha256=sha(f)) for k,f in files.items()},nn_arms=p['nn_arms'],rapfi_arms=p['rapfi_arms'],workers=6,scope='fresh ARENA families only, paired colors; H96_STATIC directly executes Q64 without probe callback; H97 actual frozen active hurdle; old policy binaries unchanged; native audit snapshots disabled for timing'))
def check():
 z=read(D/'ARENA_FREEZE97.json')
 for k,f in z['files'].items():assert sha(Path(f['path']))==f['sha256'],k
 p,mods96,mods,m,rp,hm=load();assert p['nn_arms']==z['nn_arms'] and p['rapfi_arms']==z['rapfi_arms']
 return p,mods96,mods,m,rp,hm,z
def pack(q,h,arm):
 return dict(move=q['move'],calls=q['actual_nn'],visits=q['visits'],cap=q['cap'],route=q['kind'],arm=arm,history=h.copy(),cpu_ns=q['cpu_ns'],wall_ns=q['wall_ns'],trace=q.get('options96',{}).get('trace',[]),receipt=q)
def nn_move(s,oldnative,ref,h,arm,seed,ctx,m,mods96,mods):
 if arm in mods:return pack(s.retain97(h,seed,arm,ctx,mods[arm],False),h,arm)
 if arm in ('M3_NATIVE','MUT1'):
  a='M3' if arm=='M3_NATIVE' else arm
  return pack(oldnative.option96(h,seed,a,ctx,mods96[a],False),h,arm)
 return old.nn_move(ref,h,arm,seed,ctx,m)
def nn_game(s,oldnative,ref,j,seed,color,arm,ctx,m,mods96,mods):
 h=j['opening'].copy();rows=[];n=s.ev.rows
 while old.outcome(h) is None:
  c=1-2*(len(h)%2);a=arm if c==color else 'B32'
  r=nn_move(s,oldnative,ref,h,a,seed,ctx,m,mods96,mods);r['side']=c
  assert r['history']==h and r['move'] not in h
  rows.append(r);h.append(r['move'])
 w=old.outcome(h);assert sum(r['calls'] for r in rows)==s.ev.rows-n
 return dict(job=j,seed=seed,color=color,arm=arm,history=h,winner=w,rows=rows)
def rap_move(s,h,j,arm,m,hm):
 if arm=='H97':
  old.safe.gate=hurdle97.gate;z=old.safe.execute(s,h,j,True,'PROBE_LEARN',hm['model'])
  return dict(move=z['move'],calls=z['nn'],visits=z['visits'],arm=arm,history=h.copy(),side=z['player'],route=z['receipt']['cause'],cpu_ns=z['cpu_ns'],wall_ns=z['wall_ns'],probe=z['probe94'],receipt=z['receipt'],request=z['request'])
 r=old.rap_move(s,h,j,'OPTIONS' if arm=='OPTIONS95' else 'Q64' if arm=='H96_STATIC' else arm,m);r['arm']=arm;return r
def rap_game(s,j,color,arm,m,hm):
 h=j['opening'].copy();rows=[]
 while True:
  _,side,w=old.rf.e.replay(h,'freestyle')
  if w is not None:break
  a=arm if side==color else 'B128';r=rap_move(s,h,j,a,m,hm)
  assert r['side']==side and r['move'] not in h and r['history']==h
  rows.append(r);h.append(r['move'])
 return dict(job=j,color=color,arm=arm,history=h,winner=w,rows=rows)
def nnworker(seed,i):
 p,mods96,mods,m,rp,hm,z=check();ev=old.load_eval(seed);ctx=old.nn_setup();ct=C.Counter();path=RUN/f'NN_{seed}_{i}.jsonl.gz';assert not path.exists()
 with Resident97(ev,bin=NATIVE97) as s,prev.Resident96(ev,bin=prev.NATIVE96) as v,old.SequentialResident(ev,bin=old.NATIVE) as ref,gzip.open(path,'wt',compresslevel=3) as f:
  for j in [j for j in p['nn'] if j['split']=='ARENA'][i::2]:
   arms=[('B32',1)]+[(a,c) for a in z['nn_arms'] for c in j['color_order']]
   random.Random(202611309707+seed*100+j['id']).shuffle(arms)
   for a,c in arms:
    g=nn_game(s,v,ref,j,seed,c,a,ctx,m,mods96,mods)
    f.write(json.dumps(g,separators=(',',':'),allow_nan=False)+'\n');ct.update(games=1,calls=sum(r['calls'] for r in g['rows']),moves=len(g['rows']))
   f.flush();ct['families']+=1
  assert ev.rows==s.checked+v.checked+ref.checked==ct['calls']
 print('NN',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct),lane='NN',seed=seed,shard=i)
def rapworker(i):
 p,mods96,mods,m,rp,hm,z=check();ct=C.Counter();path=RUN/f'RAPFI_{i}.jsonl.gz';assert not path.exists()
 with old.safe.Server(rp['binary']) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in [j for j in p['rapfi'] if j['split']=='ARENA'][i::2]:
   arms=[('B128',1)]+[(a,c) for a in z['rapfi_arms'] for c in j['color_order']]
   random.Random(j['seed']+97).shuffle(arms)
   for a,c in arms:
    g=rap_game(s,j,c,a,m,hm);f.write(json.dumps(g,separators=(',',':'),allow_nan=False)+'\n');ct.update(games=1,calls=sum(r['calls'] for r in g['rows']),moves=len(g['rows']))
   f.flush();ct['families']+=1
 print('RAPFI',i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct),lane='RAPFI',shard=i)
def worker(a):return nnworker(*a[1:]) if a[0]=='NN' else rapworker(*a[1:])
def run():
 p,mods96,mods,m,rp,hm,z=check();seeds=sorted(map(int,p['models']))
 args=[('RAPFI',0),('RAPFI',1)]+[('NN',seed,i) for seed in seeds for i in (0,1)]
 with ProcessPoolExecutor(max_workers=z['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert sum(x['counts']['games'] for x in fs if x['lane']=='NN')==32*len(seeds)*(1+2*len(z['nn_arms']))
 assert sum(x['counts']['games'] for x in fs if x['lane']=='RAPFI')==16*(1+2*len(z['rapfi_arms']))
 dump(RUN/'ARENA_LOCK.json',dict(files=fs,counts=dict(ct),freeze=sha(D/'ARENA_FREEZE97.json'),source=sha(Path(__file__))))
 print('ARENA_COMPLETE97',dict(ct),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='freeze':freeze()
 elif sys.argv[1]=='run':run()
 else:raise ValueError(sys.argv[1])
