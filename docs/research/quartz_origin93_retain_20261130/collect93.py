from paths93 import *
from common93 import *
from bridge92 import SequentialResident
import json,gzip,collections as C,sys,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def locked(p,sp,seed=None):
 l=read(p/f'{sp}_LOCK.json')
 for f in l['files']:
  if seed is not None and f['seed']!=seed:continue
  q=p/f['file'];assert sha(q)==f['sha256'];yield from map(json.loads,gzip.open(q,'rt'))
def bank(seed):
 z={}
 for sp in ('RETAINED','HIST','TRAIN','TEST'):
  for e in locked(P92,sp,seed):
   for r in e['roots']:
    key=(r['family'],tuple(r['history']),r['color']);assert r['seed']==seed
    if key in z:assert z[key]['cont']==r['cont'] or all(z[key]['cont'][a]==r['cont'][a] for a in set(z[key]['cont'])&set(r['cont']))
    z[key]=r
 return z
def labels(s,ev,r,j,seed,c,ctx,old,source,arms):
 ss,d=actual_pair(r);h=r['history'];a,b0=d['base'],d['prev'];f=json.dumps(j['family'],separators=(',',':'));key=(f,tuple(h),c);reuse=old.get(key)
 if reuse is not None:
  assert reuse['stages'][str(d['k'])]==ss and reuse['readouts'][str(d['k'])]['prev']==b0
 con={};ct=C.Counter()
 for x in (a,b0):
  if reuse and str(x) in reuse['cont']:
   con[str(x)]=reuse['cont'][str(x)];ct['reused_games']+=2;ct['reused_nn']+=sum(y['nn'] for y in con[str(x)].values())
  else:
   con[str(x)]={mode:fixed_cont(s,ev,h,x,mode,seed,ctx) for mode in ('GEOM','FULL_G')}
   ct['new_games']+=2;ct['continuation_nn']+=sum(y['nn'] for y in con[str(x)].values())
  for mode,y in con[str(x)].items():assert y['forced']==x and y['color']==c and y['mode']==mode
 z={mode:[con[str(b0)][mode]['payoff']-con[str(a)][mode]['payoff'],con[str(b0)][mode]['own_nn']-con[str(a)][mode]['own_nn']] for mode in ('GEOM','FULL_G')}
 return dict(family=f,job=j,seed=seed,color=c,source=source,arms=sorted(arms),history=h,stage=d['k'],current=a,previous=b0,snapshot=ss,decision=d,cont=con,delta=z,counts=dict(ct))
def episode(s,ev,j,seed,c,ctx,source,old,ep=None):
 e0=ev.rows;names=ctx['plan']['source_arms'] if source=='HIST' else ['SX2','S04'];m=dict(old=read(P92/'CANDIDATES92.json'));games={}
 for a in names:games[a]=ep[a] if ep else play(s,ev,j['opening'],c,a,seed,ctx,m)
 ct=C.Counter(episodes=1,game_nn=0 if ep else sum(g['nn'] for g in games.values()),new_games=0 if ep else len(games),reused_games=len(games) if ep else 0)
 union={}
 for a,g in games.items():
  for r in g['rows']:
   if r['arm']!='Q' or actual_pair(r) is None:continue
   k=(tuple(r['history']),r['cap']);z=union.setdefault(k,dict(row=r,arms=[]));assert actual_pair(z['row'])[0]==actual_pair(r)[0];z['arms'].append(a)
 pairs=[]
 for x in union.values():
  z=labels(s,ev,x['row'],j,seed,c,ctx,old,source,x['arms']);ct.update(z['counts']);pairs.append(z)
 ct['pairs']=len(pairs);ct['physical']=ev.rows-e0;assert ct['physical']==ct['game_nn']+ct['continuation_nn']
 return dict(job=j,seed=seed,color=c,games=games,pairs=pairs,counts=dict(ct))
def worker(arg):
 sp,seed,i=arg;ctx=setup();p=ctx['plan'];ev=load_eval(seed);old=bank(seed);f=T/f'{sp}_{seed}_{i}.jsonl.gz';assert not f.exists();ct=C.Counter()
 with SequentialResident(ev,bin=T/'mcts_frozen92') as s,gzip.open(f,'wt',compresslevel=3) as out:
  def emit(e):ct.update(e['counts']);out.write(json.dumps(e,separators=(',',':'),allow_nan=False,default=lambda x:x.item())+'\n')
  if sp=='HIST':
   for n,ep in enumerate(locked(P92,'ARENA',seed)):
    if n%2!=i:continue
    g=ep['SX2'];emit(episode(s,ev,g['job'],seed,g['color'],ctx,sp,old,ep))
  else:
   js=[j for j in p['jobs'] if j['split']==sp]
   for j in js[i::2]:
    for c in j['color_order']:emit(episode(s,ev,j,seed,c,ctx,sp,old))
  assert ev.rows==s.checked==ct['physical']
 print(sp,seed,i,dict(ct),flush=True);return dict(file=f.name,seed=seed,shard=i,sha256=sha(f),counts=dict(ct))
def run(sp):
 p=read(D/'PLAN93.json')
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,[(sp,s,i) for s in p['seeds'] for i in range(2)]))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['episodes']==(384 if sp=='HIST' else len([j for j in p['jobs'] if j['split']==sp])*6)
 (T/f'{sp}_LOCK.json').write_text(json.dumps(dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN93.json'),runner=sha(D/'collect93.py'),common=sha(D/'common93.py'),binary=sha(T/'mcts_frozen92')),indent=2,sort_keys=True)+'\n');print(sp,'TOTAL',dict(ct),flush=True)
if __name__=='__main__':run(sys.argv[1])
