from paths98 import *
from native98 import *
from collect98 import setup
import arena96 as prev,arena97 as old97,rap_compiled98 as rap
import random,gzip,collections as C,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
COMPILED=RUN/'mcts_native98_compiled'
def load():
 p,m,rp,hm=setup();mods=read(D/'MODELS98.json');mods96=read(P96/'MODELS96.json');rm=read(D/'RAPFI_MODEL98.json')['model']
 assert sha(NATIVE98)==read(D/'BINARY98.json')['sha256'] and sha(COMPILED)==read(D/'BINARY98_COMPILED.json')['sha256']
 return p,m,rp,hm,mods,mods96,rm
def freeze():
 p,*_=load()
 files=[D/f for f in ('PLAN98.json','MODELS98.json','PROJECTED98.json','RAPFI_MODEL98.json','COMPILED98.json','TARGETDEV_LOCK98.json','native98.py','rap_compiled98.py','policy98.py','candidates98.py')]+[Path(__file__),NATIVE98,COMPILED,old.NATIVE,prev.NATIVE96]
 dump(D/'ARENA_FREEZE98.json',dict(files={str(f):sha(f) for f in files},nn_arms=p['nn_arms'],rapfi_arms=p['rapfi_arms']+['TARGET_COMPILED'],workers=6,scope='24 NN and 16 Rapfi new ARENA families, paired colors. Add compiled alias before first game, no arena tuning. B/B mirror counted once. Same evaluator on both sides. Native/reference audit snapshots disabled.'))
def check():
 z=read(D/'ARENA_FREEZE98.json')
 for f,h in z['files'].items():assert sha(f)==h,f
 return (*load(),z)
def pack(q,h,arm):
 return dict(move=q['move'],calls=q['actual_nn'],visits=q['visits'],cap=q['cap'],route=q['kind'],arm=arm,history=h.copy(),cpu_ns=q['cpu_ns'],wall_ns=q['wall_ns'],trace=q.get('options96',{}).get('trace',[]),receipt=q)
def nn_move(s,v,ref,h,arm,seed,ctx,m,mods,mods96):
 if arm in mods:return pack(s.challenge98(h,seed,arm,ctx,mods[arm],False),h,arm)
 if arm in ('M3_NATIVE','MUT1'):
  a='M3' if arm=='M3_NATIVE' else arm
  return pack(v.option96(h,seed,a,ctx,mods96[a],False),h,arm)
 return old.nn_move(ref,h,arm,seed,ctx,m)
def nn_game(s,v,ref,j,seed,color,arm,ctx,m,mods,mods96):
 h=j['opening'].copy();rows=[];n=s.ev.rows
 while old.outcome(h) is None:
  c=1-2*(len(h)%2);a=arm if c==color else 'B32'
  r=nn_move(s,v,ref,h,a,seed,ctx,m,mods,mods96);r['side']=c;assert r['history']==h and r['move'] not in h
  rows.append(r);h.append(r['move'])
 assert s.ev.rows-n==sum(r['calls'] for r in rows)
 return dict(job=j,seed=seed,color=color,arm=arm,history=h,winner=old.outcome(h),rows=rows)
def rap_move(s,h,j,arm,m,hm,rm):
 if arm.startswith('TARGET_'):
  mask=(15,170) if arm=='TARGET_ALWAYS' else (rm['buy_mask'],rm['switch_mask'])
  r=rap.move(s,h,j,mask,arm=='TARGET_COMPILED');r['arm']=arm;return r
 return old97.rap_move(s,h,j,arm,m,hm)
def rap_game(s,j,color,arm,m,hm,rm):
 h=j['opening'].copy();rr=[]
 while True:
  _,side,w=old.rf.e.replay(h,'freestyle')
  if w is not None:break
  a=arm if side==color else 'B128';r=rap_move(s,h,j,a,m,hm,rm);assert r['side']==side and r['move'] not in h and r['history']==h
  rr.append(r);h.append(r['move'])
 return dict(job=j,color=color,arm=arm,history=h,winner=w,rows=rr)
def nnworker(seed,i):
 p,m,rp,hm,mods,mods96,rm,z=check();ev=old.load_eval(seed);ctx=old.nn_setup();ct=C.Counter();path=RUN/f'NN_{seed}_{i}.jsonl.gz';assert not path.exists()
 with Resident98(ev,bin=NATIVE98) as s,prev.Resident96(ev,bin=prev.NATIVE96) as v,old.SequentialResident(ev,bin=old.NATIVE) as ref,gzip.open(path,'wt',compresslevel=3) as f:
  for j in [j for j in p['nn'] if j['split']=='ARENA'][i::2]:
   arms=[('B32',1)]+[(a,c) for a in z['nn_arms'] for c in j['color_order']];random.Random(202611309807+seed*100+j['id']).shuffle(arms)
   for a,c in arms:
    g=nn_game(s,v,ref,j,seed,c,a,ctx,m,mods,mods96);f.write(json.dumps(g,separators=(',',':'),allow_nan=False)+'\n')
    ct.update(games=1,calls=sum(r['calls'] for r in g['rows']),moves=len(g['rows']))
   f.flush();ct['families']+=1
  assert ev.rows==s.checked+v.checked+ref.checked==ct['calls']
 print('NN98',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct),lane='NN',seed=seed,shard=i)
def rapworker(i):
 p,m,rp,hm,mods,mods96,rm,z=check();ct=C.Counter();path=RUN/f'RAPFI_{i}.jsonl.gz';assert not path.exists()
 with old.safe.Server(COMPILED) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in [j for j in p['rapfi'] if j['split']=='ARENA'][i::2]:
   arms=[('B128',1)]+[(a,c) for a in z['rapfi_arms'] for c in j['color_order']];random.Random(j['seed']+98).shuffle(arms)
   for a,c in arms:
    g=rap_game(s,j,c,a,m,hm,rm);f.write(json.dumps(g,separators=(',',':'),allow_nan=False)+'\n')
    ct.update(games=1,calls=sum(r['calls'] for r in g['rows']),moves=len(g['rows']))
   f.flush();ct['families']+=1
 print('RAPFI98',i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct),lane='RAPFI',shard=i)
def worker(a):return nnworker(*a[1:]) if a[0]=='NN' else rapworker(*a[1:])
def run():
 p,m,rp,hm,mods,mods96,rm,z=check();seeds=sorted(map(int,p['models']));args=[('RAPFI',i) for i in (0,1)]+[('NN',s,i) for s in seeds for i in (0,1)]
 with ProcessPoolExecutor(max_workers=z['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert sum(f['counts']['games'] for f in fs if f['lane']=='NN')==24*3*(1+2*len(z['nn_arms']))
 assert sum(f['counts']['games'] for f in fs if f['lane']=='RAPFI')==16*(1+2*len(z['rapfi_arms']))
 dump(RUN/'ARENA_LOCK.json',dict(files=fs,counts=dict(ct),freeze=sha(D/'ARENA_FREEZE98.json'),source=sha(Path(__file__))))
 print('ARENA98_COMPLETE',dict(ct),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='freeze':freeze()
 else:run()
