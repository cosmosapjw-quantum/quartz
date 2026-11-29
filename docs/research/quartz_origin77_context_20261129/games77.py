from plan77 import D,P,T,sha,read
from policy77 import choose,b
import sys,json,gzip,random,collections,time,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(P))
from eval76 import Resident,load_eval,from_history,won,FULL
import native58
def play(s,ev,start,color,arm,doc,ref,joint):
 h=list(start);rows=[];lam=.5;e0=ev.rows;cfg=b.config(arm['genes'],8,arm['adaptive'])
 while True:
  a,bb=from_history(h);w=1 if won(a) else -1 if won(bb) else 0 if a|bb==FULL else None
  if w is not None:break
  side=1-2*(len(h)%2);q=side==color
  if q:
   r,c=s.resident(h,lambda p:choose(p,doc,ref,joint,arm,lam));m=r['move']
   t=time.perf_counter_ns();cpu=time.process_time_ns()
   if c is not None:
    m=b.readout(r,c);lam1=b.update(cfg,lam,r['visits'])
    r['budget77']=dict(decision=c,chosen=m,next_price=lam1);lam=lam1
   r['cpu_ns']+=time.process_time_ns()-cpu;r['wall_ns']+=time.perf_counter_ns()-t
  else:r=s.search(h,False);m=r['move']
  assert r['history']==h and m not in h and 0<=m<49
  r.update(arm='Q' if q else 'B',player=side,ply=len(h),played=m);rows.append(r);h.append(m)
 g=dict(history=h,rows=rows,winner=w,score2=1+color*w,actual_nn=sum(r['actual_nn'] for r in rows))
 assert ev.rows-e0==g['actual_nn'];return g
def worker(args):
 seed,i,jobs,arms,mode=args;native58.T=T
 ev=load_eval(seed);doc=read(P.parent/'quartz_origin75_typed_20261129'/'MODEL.json')['O73'];ref=read(P/'REFERENCE.json')['features'];joint=read(D/'ARCHIVE77.json')['rank_reference'];path=T/f'{mode}_{seed}_{i}.jsonl.gz';assert not path.exists()
 ct=collections.Counter()
 with Resident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in jobs:
   for color in j['color_order']:
    order=sorted(arms);random.Random(2026112977000+seed*100+j['id']*2+int(color==1)).shuffle(order);episode={}
    for arm in order:
     g=play(s,ev,j['opening'],color,arms[arm],doc,ref,joint);g.update(arm=arm,config=arms[arm],job=j,seed=seed,color=color);episode[arm]=g
     ct['games']+=1;ct['moves']+=len(g['rows']);ct['physical']+=g['actual_nn']
    f.write(json.dumps(episode,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 assert ev.rows==ct['physical']
 print(mode,'SHARD',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main(mode):
 p=read(D/'PLAN77.json');assert sha(T/'mcts_demo')==p['binary_sha256'] and sha(D/'ARCHIVE77.json')==p['archive_sha256']
 for m in p['models'].values():
  from pathlib import Path
  assert sha(Path(m['path']))==m['sha256']
 if mode=='SMOKE':
  tasks=[(101,0,p['jobs'][:1],{k:p['arms'][k] for k in ('U8','AND','REVIVE_G0_04')},mode)]
 else:
  assert mode=='DEV';tasks=[(s,i,p['jobs'][i::2],p['arms'],mode) for s in p['seeds'] for i in range(2)]
 if len(tasks)==1:fs=[worker(tasks[0])]
 else:
  with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,tasks))
 ct=collections.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['games']==(6 if mode=='SMOKE' else p['expected_games'])
 o=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN77.json'),policy=sha(D/'policy77.py'),runner=sha(D/'games77.py'),binary=p['binary_sha256'])
 (T/f'{mode}_LOCK.json').write_text(json.dumps(o,sort_keys=True,indent=2)+'\n');print(mode,dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
