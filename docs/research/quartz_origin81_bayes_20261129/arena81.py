from collect81 import setup,inputs,Resident,load_eval,outcome,native58,b
from plan81 import D,T,read,sha
from policy81 import context,evidence,decide_accept
from policy78 import program
import sys,time,json,gzip,random,collections,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def frozen():
 p=setup();m=read(D/'MODEL81.json')
 for k,f in [('plan',D/'PLAN81.json'),('fit',D/'fit81.py'),('policy',D/'policy81.py'),('train_lock',T/'TRAIN_LOCK.json'),('cal_lock',T/'CAL_LOCK.json')]:assert m[k]==sha(f)
 assert len(m['arena_arms'])==len(set(m['arena_arms']))==12
 return p,m
def variant(name,m,bin):
 if name in ('PRE','MEAN','RISK'):return m[name]['mapping'][bin],name
 if name=='GATE_U8':return 'U8','MEAN'
 if name=='GATE_F111':return 'F111','MEAN'
 return name,'PRE'
def decide(pre,doc,ref,joint,arms,name,model):
 base=b.choose(pre,doc,ref,b.config([],4,False),.5);bi=context(pre,base)
 which,gate=variant(name,model,bi)
 z=program(base,arms[which],joint,.5);z.update(program81=which,bin81=bi,gate81=gate)
 return z
def qsearch81(s,h,arms,name,doc,ref,joint,m):
 r,c=s.resident(h,lambda pre:decide(pre,doc,ref,joint,arms,name,m))
 t=time.perf_counter_ns();cpu=time.process_time_ns();move=b.readout(r,c) if c is not None else r['move'];gate=None
 if c is not None:
  y=evidence(r,c,move);use=decide_accept(m,c['gate81'],c['bin81'],c['program81'],y)
  gate=dict(proposed=move,evidence=y,accepted=use,chosen=move if use else c['anchor'])
  move=gate['chosen']
 r['cpu_ns']+=time.process_time_ns()-cpu;r['wall_ns']+=time.perf_counter_ns()-t
 assert move not in h and 0<=move<49 and r['history']==h
 if c is not None:assert move in r['resident76']['prefix']['safe']
 return r,c,move,gate
def play(s,ev,j,seed,color,which,p,m,doc,ref,joint):
 h=list(j['opening']);rows=[];e0=ev.rows
 while True:
  w=outcome(h)
  if w is not None:break
  side=1-2*(len(h)%2);q=side==color
  if q:
   r,c,move,gate=qsearch81(s,h,p['arms'],which,doc,ref,joint,m)
   if c is not None:r['voc81']=dict(decision=c,**gate)
  else:r=s.search(h,False);move=r['move']
  assert r['history']==h and move not in h and 0<=move<49
  r.update(arm='Q' if q else 'B',player=side,ply=len(h),played=move);rows.append(r);h.append(move)
 z=dict(arm=which,job=j,seed=seed,color=color,history=h,rows=rows,winner=w,score2=1+color*w,actual_nn=sum(r['actual_nn'] for r in rows))
 assert ev.rows-e0==z['actual_nn'];return z
def worker(arg):
 seed,i,jobs=arg;native58.T=T;p,m=frozen();doc,ref,joint=inputs();ev=load_eval(seed)
 path=T/f'ARENA_{seed}_{i}.jsonl.gz';assert not path.exists();ct=collections.Counter()
 with Resident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in jobs:
   for color in j['color_order']:
    order=m['arena_arms'][:];random.Random(2026112981200+seed*100+j['id']*2+int(color==1)).shuffle(order);ep={}
    for name in order:
     r=play(s,ev,j,seed,color,name,p,m,doc,ref,joint);ep[name]=r;ct['games']+=1;ct['moves']+=len(r['rows']);ct['physical']+=r['actual_nn']
    f.write(json.dumps(ep,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 assert ev.rows==ct['physical'];print('ARENA',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main():
 p,m=frozen();jobs=[j for j in p['jobs'] if j['split']=='ARENA'];args=[(s,i,jobs[i::2]) for s in p['seeds'] for i in range(2)]
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=collections.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['games']==len(jobs)*len(p['seeds'])*2*len(m['arena_arms'])
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN81.json'),runner=sha(D/'arena81.py'),collect=sha(D/'collect81.py'),policy=sha(D/'policy81.py'),model=sha(D/'MODEL81.json'),binary=p['binary_sha256'])
 (T/'ARENA_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('ARENA',dict(ct),flush=True)
if __name__=='__main__':main()
