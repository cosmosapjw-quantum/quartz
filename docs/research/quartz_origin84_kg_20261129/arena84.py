from paths84 import D,T,P83,read,sha
from collect84 import setup,inputs,load_eval,outcome,native58,b
from bridge84 import TargetResident
from policy78 import program
from policy83 import buy,score,choose_action
from policy82 import prefix_move,PREFIX
from action83 import pool,snapshot
from fit84 import choose_pre
from kg84 import updated,argmax,observation
from readout84 import native
import sys,time,json,gzip,random,collections,multiprocessing as mp,math
from concurrent.futures import ProcessPoolExecutor
def frozen():
 p=setup();m=read(D/'MODEL84.json');old=read(P83/'MODEL83.json')
 for k,f in [('plan',D/'PLAN84.json'),('binary',D/'BINARY84.json'),('history',D/'HIST84.json.gz'),('fit',D/'fit84.py'),('policy',D/'kg84.py'),('old_model',P83/'MODEL83.json'),('train_lock',T/'TRAIN_LOCK.json'),('cal_lock',T/'CAL_LOCK.json')]:assert m[k]==sha(f)
 assert sha(T/'libreadout84.so')==read(D/'BINARY84.json')['readout']
 assert len(m['arena_arms'])==len(set(m['arena_arms']))
 return p,m,old
def decide(pre,doc,ref,joint,arms,name,m,old,seed):
 base=b.choose(pre,doc,ref,b.config([],4,False),.5)
 a=m['aliases'].get(name,name)
 if a in ('SELECT83','NATIVE83','E0083'):
  g='E00' if a=='E0083' else old['selected'];z=old['grammars'][g];paid=buy(z['model'],pre,base,seed,z['spec']);which='U8' if paid else 'C0'
  c=program(base,arms[which],joint,.5);c.update(kind84='OLD',grammar84=g,program84=which,paid84=paid,backend84='RUST' if a=='NATIVE83' else 'PYTHON')
 elif a in m['grammars']:
  g=m['grammars'][a];ids,mu,K,t,vs=choose_pre(g['model'],m['obs'],pre,base,seed,g['spec'])
  c=program(base,arms['C0'],joint,.5);c.update(kind84='NEW',grammar84=a,program84='TARGET' if t is not None else 'C0',paid84=t is not None,ids84=ids,mu84=mu.tolist(),K84=K.tolist(),purchase84=vs,backend84='RUST' if t is None else 'PYTHON_KG')
  if t is not None:c.update(visits=8,genes=[],target84=t)
 else:
  c=program(base,arms[a],joint,.5);c.update(kind84='FIXED',grammar84=None,program84=a,paid84=c['visits']>4,backend84='NATIVE_LEGACY')
 return c
def qsearch84(s,h,arms,name,doc,ref,joint,m,old,seed):
 r,c=s.resident(h,lambda pre:decide(pre,doc,ref,joint,arms,name,m,old,seed))
 t=time.perf_counter_ns();cpu=time.process_time_ns();move=b.readout(r,c) if c is not None else r['move'];gate=None
 if c is not None:
  pre=r['resident76']['prefix'];kind=c['kind84'];g=c['grammar84'];a=c['program84'];scores=None;obs=None
  if kind=='OLD':
   z=old['grammars'][g];spec=z['spec'];model=z['model'];paid=c['paid84'];snap=snapshot(pre,r if paid else None)
   if c['backend84']=='RUST':move,scores=native(model,snap,c,seed,int(paid),spec,.01)
   else:
    move=choose_action(model,snap,c,seed,int(paid),spec,.01)
    scores={str(i):score(model,snap,c,i,seed,int(paid),spec,.01) for i in pool(snap,c['anchor'],spec['pool'])}
  elif kind=='NEW':
   z=m['grammars'][g];spec=z['spec'];ids=c['ids84'];mu=c['mu84']
   if c['paid84']:
    import numpy as np
    a=c['target84'];post=snapshot(pre,r);obs=observation(pre,post,a);mu=updated(np.array(mu),np.array(c['K84']),ids,a,m['obs'],pre,c,post).tolist()
    move=argmax(ids,mu,c['anchor']);scores=dict(zip(map(str,ids),mu))
   else:
    move,scores=native(z['model'],pre,c,seed,0,dict(pool=spec['pool'],groups=spec['groups'],gate='MEAN'),.01)
    assert move==argmax(ids,mu,c['anchor']) and set(scores)==set(map(str,ids)) and all(abs(scores[str(i)]-v)<1e-10 for i,v in zip(ids,mu))
  elif a in PREFIX:move=prefix_move(pre,c['anchor'],a)
  gate=dict(decision=c,chosen=move,changed=move!=c['anchor'],scores=scores,observation=obs,physical_extra=r['actual_nn']-pre['physical'])
  assert move in pre['safe'] and gate['physical_extra']>=0
 r['cpu_ns']+=time.process_time_ns()-cpu;r['wall_ns']+=time.perf_counter_ns()-t
 assert move not in h and 0<=move<49 and r['history']==h
 return r,c,move,gate
def play(s,ev,j,seed,color,which,p,m,old,doc,ref,joint):
 h=list(j['opening']);rows=[];e0=ev.rows
 while True:
  w=outcome(h)
  if w is not None:break
  side=1-2*(len(h)%2);q=side==color
  if q:
   r,c,move,gate=qsearch84(s,h,p['arms'],which,doc,ref,joint,m,old,seed)
   if gate is not None:r['voc84']=gate
  else:r=s.search(h,False);move=r['move']
  assert r['history']==h and move not in h and 0<=move<49
  r.update(arm='Q' if q else 'B',player=side,ply=len(h),played=move);rows.append(r);h.append(move)
 z=dict(arm=which,job=j,seed=seed,color=color,history=h,rows=rows,winner=w,score2=1+color*w,actual_nn=sum(r['actual_nn'] for r in rows))
 assert ev.rows-e0==z['actual_nn'];return z
def worker(arg):
 seed,i,jobs=arg;native58.T=T;p,m,old=frozen();doc,ref,joint=inputs();ev=load_eval(seed)
 path=T/f'ARENA_{seed}_{i}.jsonl.gz';assert not path.exists();ct=collections.Counter()
 with TargetResident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in jobs:
   for color in j['color_order']:
    order=m['arena_arms'][:];random.Random(2026112984200+seed*100+j['id']*2+int(color==1)).shuffle(order);ep={}
    for name in order:
     r=play(s,ev,j,seed,color,name,p,m,old,doc,ref,joint);ep[name]=r;ct['games']+=1;ct['moves']+=len(r['rows']);ct['physical']+=r['actual_nn']
    f.write(json.dumps(ep,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 assert ev.rows==s.checked==ct['physical'];ct['feature_rows']=s.checked;ct['leaf_rows']=s.deep
 print('ARENA',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main():
 p,m,_=frozen();jobs=[j for j in p['jobs'] if j['split']=='ARENA'];args=[(s,i,jobs[i::2]) for s in p['seeds'] for i in range(2)]
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=collections.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['games']==len(jobs)*len(p['seeds'])*2*len(m['arena_arms'])
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN84.json'),runner=sha(D/'arena84.py'),collect=sha(D/'collect84.py'),policy=sha(D/'kg84.py'),bridge=sha(D/'bridge84.py'),model=sha(D/'MODEL84.json'),binary=read(D/'BINARY84.json')['binary'])
 (T/'ARENA_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('ARENA',dict(ct),flush=True)
if __name__=='__main__':main()
