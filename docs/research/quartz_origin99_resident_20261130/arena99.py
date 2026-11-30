from paths99 import *
from resident99 import *
from collect98 import setup
import arena96 as prev,rap_compiled98 as fresh,policy98 as pol
import collections as C,random,gzip,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def load():
 p=read(D/'PLAN99.json');p98,m,rp,hm=setup()
 assert p['models']==p98['models'] and p['rapfi_assets']==p98['rapfi_assets']
 for f,h in read(D/'BINARY99.json')['binaries'].items():assert sha(f)==h
 mods96=read(P96/'MODELS96.json');mods=read(D/'NN_MODELS99.json');learn=read(D/'RAP_MODEL99.json')['model']
 return p,m,rp,hm,mods96,mods,learn
def freeze():
 p,*_=load()
 paths=[D/f for f in ('PLAN99.json','NN_MODELS99.json','RAP_MODEL99.json','DEV99_LOCK.json','resident99.py')]+[Path(__file__),RAP,old.NATIVE,prev.NATIVE96]
 dump(D/'ARENA_FREEZE99.json',dict(files={str(f):sha(f) for f in paths},nn_arms=p['nn_arms'],rapfi_arms=p['rapfi_arms'],workers=3,scope='frozen held-out arena, same evaluator, no post-hoc tuning. Mutations Python callback exploratory; resident Rapfi native.'))
def check():
 z=read(D/'ARENA_FREEZE99.json')
 for f,h in z['files'].items():assert sha(f)==h,f
 return (*load(),z)
def pack(q,h,arm):
 return dict(move=q['move'],calls=q['actual_nn'],visits=q['visits'],cap=q['cap'],route=q['kind'],arm=arm,history=h.copy(),cpu_ns=q['cpu_ns'],wall_ns=q['wall_ns'],trace=q.get('options96',{}).get('trace',[]),receipt=q)
def nn_move(v,ref,h,arm,seed,ctx,m,mods96,mods):
 if arm in mods:
  t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(ref.clock);n=ref.ev.rows
  ctrl=pol.Controller(mods[arm],seed,ctx,old.base_decision);q,_=ref.early(h,ctrl)
  assert q['actual_nn']==ref.ev.rows-n
  q.update(cpu_ns=time.process_time_ns()-c+time.clock_gettime_ns(ref.clock)-clk,wall_ns=time.perf_counter_ns()-t,trace99=ctrl.trace)
  return pack(q,h,arm)
 if arm=='M3_NATIVE':return pack(v.option96(h,seed,'M3',ctx,mods96['M3'],False),h,arm)
 return old.nn_move(ref,h,arm,seed,ctx,m)
def nn_game(v,ref,j,seed,color,arm,ctx,m,mods96,mods):
 h=j['opening'].copy();rows=[];n=ref.ev.rows
 while old.outcome(h) is None:
  side=1-2*(len(h)%2);a=arm if side==color else 'B32'
  r=nn_move(v,ref,h,a,seed,ctx,m,mods96,mods);r['side']=side
  assert r['history']==h and r['move'] not in h;rows.append(r);h.append(r['move'])
 assert ref.ev.rows-n==sum(r['calls'] for r in rows)
 return dict(job=j,seed=seed,color=color,arm=arm,history=h,winner=old.outcome(h),rows=rows)
def rap_arm(s,h,j,arm,m,learn):
 if arm=='TARGET_ALWAYS':
  z=fresh.move(s,h,j,(15,170));z['arm']=arm;return z
 if arm.startswith('RES_') or arm=='BROAD4':
  if arm=='RES_LEARN':mode,mask=learn['mode'],learn['mask']
  else:mode,mask={'RES_INC':1,'RES_POOL':2,'RES_GUARD':3,'BROAD4':4}[arm],15
  z=rap_move(s,h,j,mode,mask);z['arm']=arm;return z
 return old.rap_move(s,h,j,arm,m)
def rap_game(s,j,c,a,m,learn):
 h=j['opening'].copy();rows=[]
 while True:
  _,side,w=old.rf.e.replay(h,'freestyle')
  if w is not None:break
  z=rap_arm(s,h,j,a if side==c else 'B128',m,learn)
  assert z['side']==side and z['move'] not in h and z['history']==h
  rows.append(z);h.append(z['move'])
 return dict(job=j,color=c,arm=a,history=h,winner=w,rows=rows)
def nnworker(seed):
 p,m,rp,hm,mods96,mods,learn,z=check();ev=old.load_eval(seed);ctx=old.nn_setup();ct=C.Counter();path=RUN/f'NN99_{seed}.jsonl.gz';assert not path.exists()
 with prev.Resident96(ev,bin=prev.NATIVE96) as v,old.SequentialResident(ev,bin=old.NATIVE) as ref,gzip.open(path,'wt',compresslevel=3) as f:
  for j in p['nn']:
   arms=[('B32',1)]+[(a,c) for a in z['nn_arms'] for c in j['color_order']]
   random.Random(202611309907+seed*100+j['id']).shuffle(arms)
   for a,c in arms:
    g=nn_game(v,ref,j,seed,c,a,ctx,m,mods96,mods);f.write(json.dumps(g,separators=(',',':'),allow_nan=False)+'\n')
    ct.update(games=1,calls=sum(r['calls'] for r in g['rows']),moves=len(g['rows']))
   f.flush();ct['families']+=1
  assert ev.rows==v.checked+ref.checked==ct['calls']
 print('NN99',seed,dict(ct),flush=True);return dict(lane='NN',file=path.name,sha256=sha(path),counts=dict(ct),seed=seed)
def rapworker(i):
 p,m,rp,hm,mods96,mods,learn,z=check();ct=C.Counter();path=RUN/f'RAPFI99_{i}.jsonl.gz';assert not path.exists()
 with old.safe.Server(RAP) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in [x for x in p['rapfi'] if x['split']=='ARENA'][i::2]:
   arms=[('B128',1)]+[(a,c) for a in z['rapfi_arms'] for c in j['color_order']]
   random.Random(j['seed']+99).shuffle(arms)
   for a,c in arms:
    g=rap_game(s,j,c,a,m,learn);f.write(json.dumps(g,separators=(',',':'),allow_nan=False)+'\n')
    ct.update(games=1,calls=sum(r['calls'] for r in g['rows']),moves=len(g['rows']))
   f.flush();ct['families']+=1
 print('RAPFI99',i,dict(ct),flush=True);return dict(lane='RAPFI',file=path.name,sha256=sha(path),counts=dict(ct),shard=i)
def worker(a):return nnworker(a[1]) if a[0]=='NN' else rapworker(a[1])
def main():
 if sys.argv[1]=='freeze':freeze();return
 p,m,rp,hm,mods96,mods,learn,z=check()
 jobs=[('RAPFI',0),('RAPFI',1)]+[('NN',s) for s in sorted(map(int,p['models']))]
 with ProcessPoolExecutor(max_workers=z['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,jobs))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert sum(f['counts']['games'] for f in fs if f['lane']=='NN')==16*3*(1+2*len(z['nn_arms']))
 assert sum(f['counts']['games'] for f in fs if f['lane']=='RAPFI')==16*(1+2*len(z['rapfi_arms']))
 dump(D/'ARENA_LOCK99.json',dict(files=fs,counts=dict(ct),freeze=sha(D/'ARENA_FREEZE99.json'),source=sha(Path(__file__))))
 print('ARENA99_DONE',dict(ct),flush=True)
if __name__=='__main__':main()
