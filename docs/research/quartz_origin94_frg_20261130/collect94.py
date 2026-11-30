from paths94 import *
from common94 import setup,load_eval
from common93 import play,actual_pair
from common91 import cont as fixed_cont
from collect93 import bank
from bridge92 import SequentialResident
import json,gzip,collections as C,sys,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

def locked(p,sp,seed=None):
 l=read(p/f'{sp}_LOCK.json')
 for f in l['files']:
  if seed is not None and f['seed']!=seed:continue
  q=p/f['file'];assert sha(q)==f['sha256'];yield from map(json.loads,gzip.open(q,'rt'))

def labels(s,ev,r,j,seed,c,ctx,old,source,arms):
 ss,d=actual_pair(r);h=r['history'];a,b=d['base'],d['prev'];f=json.dumps(j['family'],separators=(',',':'));key=(f,tuple(h),c);reuse=old.get(key)
 if reuse is not None:assert reuse['stages'][str(d['k'])]==ss
 con={};ct=C.Counter()
 for x in (a,b):
  if reuse and str(x) in reuse['cont']:
   con[str(x)]={'GEOM':reuse['cont'][str(x)]['GEOM']};ct['reused_games']+=1;ct['reused_nn']+=con[str(x)]['GEOM']['nn']
  else:
   con[str(x)]={'GEOM':fixed_cont(s,ev,h,x,'GEOM',seed,ctx)}
   ct['new_games']+=1;ct['continuation_nn']+=con[str(x)]['GEOM']['nn']
  y=con[str(x)]['GEOM'];assert y['forced']==x and y['color']==c and y['mode']=='GEOM'
 x,y=con[str(a)]['GEOM'],con[str(b)]['GEOM'];z={'GEOM':[y['payoff']-x['payoff'],y['own_nn']-x['own_nn']]}
 return dict(family=f,job=j,seed=seed,color=c,source=source,arms=sorted(arms),history=h,stage=d['k'],current=a,previous=b,snapshot=ss,decision=d,cont=con,delta=z,counts=dict(ct),context=dict(lane='NN7K4',continuation='GEOM',source_policy=sorted(arms),sunk_root_calls=r['actual_nn'],coupling='same seed/reset fixed downstream and B32',paired_cost='signed own future physical calls'))

def episode(s,ev,j,seed,c,ctx,sp,old,ep=None):
 e0=ev.rows;names=ctx['plan']['source_arms'] if sp=='HIST' else ['SX2','S04'];m=dict(old=read(P92/'CANDIDATES92.json'))
 games={a:ep[a] if ep else play(s,ev,j['opening'],c,a,seed,ctx,m) for a in names}
 ct=C.Counter(episodes=1,game_nn=0 if ep else sum(g['nn'] for g in games.values()),new_games=0 if ep else len(games),reused_games=len(games) if ep else 0)
 union={};exposure=C.Counter()
 for a,g in games.items():
  for r in g['rows']:
   if r['arm']!='Q':continue
   exposure[a+'/own_roots']+=1
   if actual_pair(r) is None:continue
   exposure[a+'/changed_stops']+=1
   k=(tuple(r['history']),r['cap']);z=union.setdefault(k,dict(row=r,arms=[]));assert actual_pair(z['row'])[0]==actual_pair(r)[0];z['arms'].append(a)
 pairs=[]
 for x in union.values():
  z=labels(s,ev,x['row'],j,seed,c,ctx,old,sp,x['arms']);ct.update(z['counts']);pairs.append(z)
 ct['pairs']=len(pairs);ct['physical']=ev.rows-e0;assert ct['physical']==ct['game_nn']+ct['continuation_nn']
 return dict(job=j,seed=seed,color=c,games=games,pairs=pairs,counts=dict(ct),exposure=dict(exposure))

def worker(arg):
 sp,seed,i=arg;ctx=setup();p=ctx['plan'];ev=load_eval(seed);old=bank(seed);f=T/f'{sp}_{seed}_{i}.jsonl.gz';assert not f.exists();ct=C.Counter()
 with SequentialResident(ev,bin=T/'mcts_frozen93') as s,gzip.open(f,'wt',compresslevel=3) as out:
  def emit(e):ct.update(e['counts']);out.write(json.dumps(e,separators=(',',':'),allow_nan=False,default=lambda x:x.item())+'\n');out.flush()
  if sp=='HIST':
   for n,ep in enumerate(locked(P93,'ARENA',seed)):
    if n%2!=i:continue
    g=ep['SX2'];emit(episode(s,ev,g['job'],seed,g['color'],ctx,sp,old,ep))
  else:
   js=[j for j in p['jobs'] if j['split']==sp]
   for j in js[i::2]:
    for c in j['color_order']:emit(episode(s,ev,j,seed,c,ctx,sp,old))
  assert ev.rows==s.checked==ct['physical']
 print(sp,seed,i,dict(ct),flush=True);return dict(file=f.name,seed=seed,shard=i,sha256=sha(f),counts=dict(ct))

def run(sp):
 assert sp in ('HIST','TRAIN');p=read(D/'PLAN94.json')
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,[(sp,s,i) for s in p['seeds'] for i in range(2)]))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['episodes']==(288 if sp=='HIST' else len([j for j in p['jobs'] if j['split']==sp])*6)
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN94.json'),runner=sha(D/'collect94.py'),common=sha(D/'common94.py'),binary=sha(T/'mcts_frozen93'),source_arena93=sha(P93/'ARENA_LOCK.json') if sp=='HIST' else None)
 (T/f'{sp}_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print(sp,'TOTAL',dict(ct),flush=True)
if __name__=='__main__':run(sys.argv[1])
