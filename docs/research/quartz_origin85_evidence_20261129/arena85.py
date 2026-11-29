from paths85 import D,T,P84,P83,read,sha
from collect85 import setup,inputs,load_eval,outcome,native58,b
from bridge85 import TraceResident
from policy78 import program
from arena84 import qsearch84
from kg85 import decide,update
from kg84 import argmax
from sensors85 import trace
from readout85 import native
import time,json,gzip,random,collections,multiprocessing as mp,numpy as np
from concurrent.futures import ProcessPoolExecutor
def frozen():
 p=setup();m=read(D/'MODEL85.json');old=read(P84/'MODEL84.json');old83=read(P83/'MODEL83.json')
 for k,f in [('plan',D/'PLAN85.json'),('binary',D/'BINARY85.json'),('history',D/'HIST85.json.gz'),('fit',D/'fit85.py'),('policy',D/'kg85.py'),('old_model',P84/'MODEL84.json'),('old83_model',P83/'MODEL83.json'),('train_lock',T/'TRAIN_LOCK.json'),('cal_lock',T/'CAL_LOCK.json')]:assert m[k]==sha(f)
 assert sha(T/'libreadout84.so')==read(D/'BINARY85.json')['readout']
 assert len(m['arena_arms'])==len(set(m['arena_arms']))
 return p,m,old,old83
def plan_decision(pre,doc,ref,joint,arms,g,seed):
 base=b.choose(pre,doc,ref,b.config([],4,False),.5);ids,mu,K,t,vs=decide(g['model'],g['channels'],pre,base,seed,g['spec'])
 c=program(base,arms['C0'],joint,.5);c.update(ids85=ids,mu85=mu.tolist(),K85=K.tolist(),target85=t,values85=vs)
 if t is not None:c.update(visits=4+t[1],genes=[],target84=t[0],trace85=True)
 return c
def search(s,h,arms,name,doc,ref,joint,m,old,old83,seed):
 a=m['aliases'].get(name,name)
 if a not in m['grammars']:
  r,c,mv,g=qsearch84(s,h,arms,'CHOSEN' if a=='KX5' else a,doc,ref,joint,old,old83,seed)
  return r,mv,'voc84',g
 g=m['grammars'][a];r,c=s.resident(h,lambda p:plan_decision(p,doc,ref,joint,arms,g,seed))
 cpu=time.process_time_ns();wall=time.perf_counter_ns();gate=None;mv=r['move']
 if c is not None:
  pre=r['resident76']['prefix'];t=c['target85'];ids=c['ids85'];mu=c['mu85'];z=None
  if t:
   a0,k=t;z=trace(pre,r,a0);mu=update(mu,c['K85'],ids,a0,k,g['channels'][str(k)],pre,c,z).tolist();mv=argmax(ids,mu,c['anchor']);sc=dict(zip(map(str,ids),mu))
  else:
   sp=g['spec'];mv,sc=native(g['model'],pre,c,seed,0,dict(pool=sp['pool'],groups=sp['groups'],gate='MEAN'),.01)
   assert mv==argmax(ids,mu,c['anchor']) and all(abs(sc[str(i)]-v)<1e-10 for i,v in zip(ids,mu))
  gate=dict(decision=c,grammar=m['aliases'].get(name,name),chosen=mv,scores=sc,trace=z,changed=mv!=c['anchor'],physical_extra=r['actual_nn']-pre['physical'])
  assert mv in pre['safe'] and gate['physical_extra']>=0
 r['cpu_ns']+=time.process_time_ns()-cpu;r['wall_ns']+=time.perf_counter_ns()-wall
 assert mv not in h and 0<=mv<49 and r['history']==h
 return r,mv,'voc85',gate
def play(s,ev,j,seed,color,name,p,m,old,old83,doc,ref,joint):
 h=j['opening'].copy();rows=[];e0=ev.rows
 while outcome(h) is None:
  side=1-2*(len(h)%2);q=side==color
  if q:
   r,mv,key,g=search(s,h,p['arms'],name,doc,ref,joint,m,old,old83,seed)
   if g is not None:r[key]=g
  else:r=s.search(h,False);mv=r['move']
  assert r['history']==h and mv not in h and 0<=mv<49
  r.update(arm='Q' if q else 'B',player=side,ply=len(h),played=mv);rows.append(r);h.append(mv)
 w=outcome(h);z=dict(arm=name,job=j,seed=seed,color=color,history=h,rows=rows,winner=w,score2=1+color*w,actual_nn=sum(r['actual_nn'] for r in rows))
 assert ev.rows-e0==z['actual_nn'];return z
def worker(arg):
 seed,i,jobs=arg;native58.T=T;p,m,old,old83=frozen();doc,ref,joint=inputs();ev=load_eval(seed)
 path=T/f'ARENA_{seed}_{i}.jsonl.gz';assert not path.exists();ct=collections.Counter()
 with TraceResident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in jobs:
   for color in j['color_order']:
    order=m['arena_arms'][:];random.Random(2026112985200+seed*100+j['id']*2+int(color==1)).shuffle(order);ep={}
    for name in order:
     r=play(s,ev,j,seed,color,name,p,m,old,old83,doc,ref,joint);ep[name]=r;ct['games']+=1;ct['moves']+=len(r['rows']);ct['physical']+=r['actual_nn']
    f.write(json.dumps(ep,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 assert ev.rows==s.checked==ct['physical'];ct['feature_rows']=s.checked;ct['leaf_rows']=s.deep
 print('ARENA',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main():
 p,m,_,_=frozen();jobs=[j for j in p['jobs'] if j['split']=='ARENA'];args=[(s,i,jobs[i::2]) for s in p['seeds'] for i in range(2)]
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=collections.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['games']==len(jobs)*len(p['seeds'])*2*len(m['arena_arms'])
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN85.json'),runner=sha(D/'arena85.py'),collect=sha(D/'collect85.py'),policy=sha(D/'kg85.py'),bridge=sha(D/'bridge85.py'),model=sha(D/'MODEL85.json'),binary=read(D/'BINARY85.json')['binary'])
 (T/'ARENA_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('ARENA',dict(ct),flush=True)
if __name__=='__main__':main()
