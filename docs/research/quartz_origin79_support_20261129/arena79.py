from collect79 import setup,inputs,Resident,load_eval,outcome,native58,b
from plan79 import D,T,read,sha
from policy79 import cell
from policy78 import program
import sys,time,json,gzip,random,collections,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def frozen():
 p=setup();m=read(D/'MODEL79.json')
 for key,file in [('plan',D/'PLAN79.json'),('fit',D/'fit79.py'),('policy',D/'policy79.py'),('train_lock',T/'TRAIN_LOCK.json'),('cal_lock',T/'CAL_LOCK.json')]:assert m[key]==sha(file)
 assert len(m['arena_arms'])==len(set(m['arena_arms']))==8
 return p,m
def decide(pre,doc,ref,joint,arms,name,model):
 base=b.choose(pre,doc,ref,b.config([],4,False),.5)
 which=model[name]['mapping'][cell(base['ranks'])] if name in ('GLOBAL','DIRECT','FACTOR') else name
 z=program(base,arms[which],joint,.5);z['program79']=which
 return z
def qsearch79(s,h,arms,name,doc,ref,joint,m):
 r,c=s.resident(h,lambda pre:decide(pre,doc,ref,joint,arms,name,m))
 t=time.perf_counter_ns();cpu=time.process_time_ns()
 move=b.readout(r,c) if c is not None else r['move']
 r['cpu_ns']+=time.process_time_ns()-cpu;r['wall_ns']+=time.perf_counter_ns()-t
 assert move not in h and 0<=move<49 and r['history']==h
 if c is not None:assert move in r['resident76']['prefix']['safe']
 return r,c,move
def play(s,ev,j,seed,color,which,p,m,doc,ref,joint):
 h=list(j['opening']);rows=[];e0=ev.rows
 while True:
  w=outcome(h)
  if w is not None:break
  side=1-2*(len(h)%2);q=side==color
  if q:
   r,c,move=qsearch79(s,h,p['arms'],which,doc,ref,joint,m)
   if c is not None:r['voc79']=dict(decision=c,chosen=move)
  else:r=s.search(h,False);move=r['move']
  assert r['history']==h and move not in h and 0<=move<49
  r.update(arm='Q' if q else 'B',player=side,ply=len(h),played=move);rows.append(r);h.append(move)
 z=dict(arm=which,job=j,seed=seed,color=color,history=h,rows=rows,winner=w,score2=1+color*w,actual_nn=sum(r['actual_nn'] for r in rows))
 assert ev.rows-e0==z['actual_nn'];return z
def worker(args):
 seed,i,jobs=args;native58.T=T;p,m=frozen();doc,ref,joint=inputs();ev=load_eval(seed)
 path=T/f'ARENA_{seed}_{i}.jsonl.gz';assert not path.exists();ct=collections.Counter()
 with Resident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in jobs:
   for color in j['color_order']:
    order=m['arena_arms'][:];random.Random(2026112979200+seed*100+j['id']*2+int(color==1)).shuffle(order);episode={}
    for name in order:
     r=play(s,ev,j,seed,color,name,p,m,doc,ref,joint);episode[name]=r;ct['games']+=1;ct['moves']+=len(r['rows']);ct['physical']+=r['actual_nn']
    f.write(json.dumps(episode,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 assert ev.rows==ct['physical'];print('ARENA',seed,i,dict(ct),flush=True)
 return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main():
 p,m=frozen();jobs=[j for j in p['jobs'] if j['split']=='ARENA'];tasks=[(s,i,jobs[i::2]) for s in p['seeds'] for i in range(2)]
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,tasks))
 ct=collections.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['games']==len(jobs)*len(p['seeds'])*2*len(m['arena_arms'])
 lock=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN79.json'),runner=sha(D/'arena79.py'),collect=sha(D/'collect79.py'),policy=sha(D/'policy79.py'),model=sha(D/'MODEL79.json'),binary=p['binary_sha256'])
 (T/'ARENA_LOCK.json').write_text(json.dumps(lock,indent=2,sort_keys=True)+'\n');print('ARENA',dict(ct),flush=True)
if __name__=='__main__':main()
