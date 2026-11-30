from paths100 import *
import live95 as old, resident99 as res99, neural100,verify100
import time,random,gzip,collections as C,multiprocessing as mp,shutil
from concurrent.futures import ProcessPoolExecutor
RAP=RUN/'mcts_native100'
def load():
 p=read(D/'PLAN100.json');pp,m,r=old.load();models=read(D/'NN_MODELS100.json')
 assert p['models']==pp['models'] and p['rapfi_assets']==pp['rapfi_assets']
 assert list(models)==sorted(models) or set(models)=={'PAID_PRIOR','PC_ADD','PC_JOINT'}
 return p,m,models
def freeze():
 p,m,models=load()
 paths=[D/f for f in ['PLAN100.json','NN_MODELS100.json','neural100.py','verify100.py','BINARY_NATIVE100.json','FAMILY_EXCLUSION100.json','WEIGHT_UPDATE_PLAN100.md']]+[Path(__file__),RAP,old.NATIVE]
 write(D/'ARENA_FREEZE100.json',dict(files={str(p):sha(p) for p in paths},nn_arms=p['nn_arms'],rapfi_arms=p['rapfi_arms'],workers=p['workers'],scope='fixed before prospective outcomes; no refit'))
 print('ARENA_FREEZE100',sha(D/'ARENA_FREEZE100.json'))
def check():
 fr=read(D/'ARENA_FREEZE100.json')
 for p,h in fr['files'].items():assert sha(p)==h,p
 return (*load(),fr)
def nn_move(s,h,a,seed,ctx,m,models):
 if a not in models:return old.nn_move(s,h,a,seed,ctx,m)
 t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(s.clock);n=s.ev.rows
 ctrl=neural100.Controller(models[a],seed,ctx,old.base_decision);z,_=s.early(h,ctrl)
 assert s.ev.rows-n==z['actual_nn'] and z['history']==h
 if ctrl.trace:assert ctrl.trace[-1]['move']==z['move'] and not ctrl.trace[-1]['go']
 return dict(move=int(z['move']),calls=z['actual_nn'],visits=z.get('visits',0),cap=z['cap'],route=z['kind'],arm=a,history=h.copy(),
  cpu_ns=time.process_time_ns()-c+time.clock_gettime_ns(s.clock)-clk,wall_ns=time.perf_counter_ns()-t,trace=ctrl.trace,receipt=z)
def rap_move(s,h,j,a,m):
 if a in ('D50','D100'):
  _,side,w=old.rf.e.replay(h,'freestyle');assert w is None
  q=dict(cmd='research_rapfi_k48',history=h.copy(),seed=old.rf.e.seed(j,len(h)),cap=64,horizons=None,lock=True,trace=False,budget88=True,
   resident100=dict(delta=.5 if a=='D50' else 1.,guard=True,audit=False,mask=15))
  t=time.perf_counter_ns();c=time.process_time_ns();r=s.request(q);cpu=time.process_time_ns()-c+sum(r['cpu_ns'])
  assert 'error' not in r,r;verify100.verify_rap(r,q)
  return dict(move=r['best'],calls=r.get('physical_nn',r['NN_calls']),visits=r['visits'],side=side,history=h.copy(),route=r['cause'],
   cpu_ns=cpu,wall_ns=time.perf_counter_ns()-t,receipt=r,request=q,arm=a)
 if a in ('GUARD99','BROAD4'):
  z=res99.rap_move(s,h,j,3 if a=='GUARD99' else 4);z['arm']=a;return z
 return old.rap_move(s,h,j,a,m)
def nn_game(s,j,seed,color,a,ctx,m,models):
 h=j['opening'].copy();rows=[];n=s.ev.rows
 while old.outcome(h) is None:
  side=1-2*(len(h)%2);r=nn_move(s,h,a if side==color else 'B32',seed,ctx,m,models);r['side']=side
  assert r['move'] not in h and r['history']==h;rows.append(r);h.append(r['move'])
 assert s.ev.rows-n==sum(r['calls'] for r in rows)
 return dict(job=j,seed=seed,color=color,arm=a,history=h,winner=old.outcome(h),rows=rows)
def rap_game(s,j,color,a,m):
 h=j['opening'].copy();rows=[]
 while True:
  _,side,w=old.rf.e.replay(h,'freestyle')
  if w is not None:break
  r=rap_move(s,h,j,a if side==color else 'B128',m)
  assert r['side']==side and r['history']==h and r['move'] not in h
  rows.append(r);h.append(r['move'])
 return dict(job=j,color=color,arm=a,history=h,winner=w,rows=rows)
def worker(arg):
 lane,i=arg;p,m,models,fr=check();ct=C.Counter();out=RUN/'evidence'/f'{lane}100_{i}.jsonl.gz';out.parent.mkdir(exist_ok=True)
 done=RUN/f'{lane}100_{i}_DONE.json'
 if done.exists():
  r=read(done);assert out.exists() and sha(out)==r['sha256'];return r
 assert not out.exists();tmp=out.with_suffix(out.suffix+'.partial')
 if tmp.exists():raise RuntimeError('Partial shard exists; diagnose and archive it explicitly before retry: '+str(tmp))
 if lane=='NN':
  ev=old.load_eval(i);ctx=old.nn_setup();server=old.SequentialResident(ev,bin=old.NATIVE);jobs=p['nn'];base='B32';arms=fr['nn_arms']
 else:server=old.safe.Server(RAP);jobs=p['rapfi'][i::2];base='B128';arms=fr['rapfi_arms']
 with server as s,gzip.open(tmp,'wt',compresslevel=3) as f:
  for j in jobs:
   turns=[(base,1)]+[(a,c) for a in arms for c in j['color_order']]
   random.Random(2026120110010+j['id']+i*100).shuffle(turns)
   for a,c in turns:
    g=nn_game(s,j,i,c,a,ctx,m,models) if lane=='NN' else rap_game(s,j,c,a,m)
    f.write(json.dumps(g,separators=(',',':'),allow_nan=False)+'\n')
    ct.update(games=1,moves=len(g['rows']),calls=sum(r['calls'] for r in g['rows']))
   f.flush();ct['families']+=1;print('ARENA100_PROGRESS',lane,i,j['id'],dict(ct),flush=True)
  if lane=='NN':assert ev.rows==s.checked==ct['calls']
 tmp.rename(out);r=dict(lane=lane,shard=i,file=str(out.relative_to(RUN)),sha256=sha(out),counts=dict(ct))
 write(RUN/f'{lane}100_{i}_DONE.json',r);print('ARENA100_DONE',r,flush=True);return r
def smoke():
 p,m,models=load();ct=C.Counter()
 with old.safe.Server(RAP) as s:
  for a in p['rapfi_arms']:
   r=rap_move(s,p['rapfi'][0]['opening'],p['rapfi'][0],a,m);ct.update(calls=r['calls'],queries=1)
 print('MAIN100_SMOKE',dict(ct))
def main():
 mode=sys.argv[1]
 if mode=='freeze':freeze();return
 if mode=='smoke':smoke();return
 p,m,models,fr=check();jobs=[('RAPFI',0),('RAPFI',1)]+[('NN',i) for i in sorted(map(int,p['models']))]
 with ProcessPoolExecutor(max_workers=fr['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,jobs))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['games']==len(p['nn'])*len(p['models'])*(1+2*len(p['nn_arms']))+len(p['rapfi'])*(1+2*len(p['rapfi_arms']))
 write(D/'ARENA_LOCK100.json',dict(files=fs,counts=dict(ct),freeze=sha(D/'ARENA_FREEZE100.json')));print('ARENA100_COMPLETE',dict(ct))
if __name__=='__main__':main()
