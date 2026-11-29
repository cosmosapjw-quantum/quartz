from collect83 import setup,inputs,load_eval,outcome,native58,b
from bridge83 import HistoryResident
from paths83 import D,T,read,sha
from policy82 import prefix_move,PREFIX
from policy78 import program
from policy83 import choose_action,buy,context_vector,score
from action83 import snapshot,pool
import sys,time,json,gzip,random,collections,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def frozen():
 p=setup();m=read(D/'MODEL83.json')
 for k,f in [('plan',D/'PLAN83.json'),('history',D/'HIST83.json.gz'),('fit',D/'fit83.py'),('policy',D/'policy83.py'),('bridge',D/'bridge83.py'),('train_lock',T/'TRAIN_LOCK.json'),('cal_lock',T/'CAL_LOCK.json')]:assert m[k]==sha(f)
 assert len(m['arena_arms'])==len(set(m['arena_arms']))==12
 return p,m
def plan_decision(pre,doc,ref,joint,arms,name,m,seed):
 base=b.choose(pre,doc,ref,b.config([],4,False),.5)
 a=m['aliases'].get(name,name);grammar=m['grammars'].get(a)
 if grammar is not None:
  spec=grammar['spec'];model=grammar['model'];paid=buy(model,pre,base,seed,spec);which='U8' if paid else 'C0'
  z=program(base,arms[which],joint,.5)
  z.update(grammar83=a,program83=which,paid83=paid)
 else:
  z=program(base,arms[a],joint,.5);z.update(grammar83=None,program83=a,paid83=z['visits']>4)
 return z
def qsearch83(s,h,arms,name,doc,ref,joint,m,seed):
 r,c=s.resident(h,lambda pre:plan_decision(pre,doc,ref,joint,arms,name,m,seed))
 t=time.perf_counter_ns();cpu=time.process_time_ns();move=b.readout(r,c) if c is not None else r['move'];gate=None
 if c is not None:
  pre=r['resident76']['prefix'];which=c['program83'];g=c['grammar83']
  if g is not None:
   spec=m['grammars'][g]['spec'];model=m['grammars'][g]['model'];paid=c['paid83'];snap=snapshot(pre,r if paid else None)
   move=choose_action(model,snap,c,seed,int(paid),spec,m['price'])
   scores={str(a):score(model,snap,c,a,seed,int(paid),spec,m['price']) for a in pool(snap,c['anchor'],spec['pool'])}
  else:
   if which in PREFIX:move=prefix_move(pre,c['anchor'],which)
   scores=None
  gate=dict(decision=c,chosen=move,changed=move!=c['anchor'],scores=scores,physical_extra=r['actual_nn']-pre['physical'])
  assert move in pre['safe'] and gate['physical_extra']>=0
 r['cpu_ns']+=time.process_time_ns()-cpu;r['wall_ns']+=time.perf_counter_ns()-t
 assert move not in h and 0<=move<49 and r['history']==h
 return r,c,move,gate
def play(s,ev,j,seed,color,which,p,m,doc,ref,joint):
 h=list(j['opening']);rows=[];e0=ev.rows
 while True:
  w=outcome(h)
  if w is not None:break
  side=1-2*(len(h)%2);q=side==color
  if q:
   r,c,move,gate=qsearch83(s,h,p['arms'],which,doc,ref,joint,m,seed)
   if gate is not None:r['voc83']=gate
  else:r=s.search(h,False);move=r['move']
  assert r['history']==h and move not in h and 0<=move<49
  r.update(arm='Q' if q else 'B',player=side,ply=len(h),played=move);rows.append(r);h.append(move)
 z=dict(arm=which,job=j,seed=seed,color=color,history=h,rows=rows,winner=w,score2=1+color*w,actual_nn=sum(r['actual_nn'] for r in rows))
 assert ev.rows-e0==z['actual_nn'];return z
def worker(arg):
 seed,i,jobs=arg;native58.T=T;p,m=frozen();doc,ref,joint=inputs();ev=load_eval(seed)
 path=T/f'ARENA_{seed}_{i}.jsonl.gz';assert not path.exists();ct=collections.Counter()
 with HistoryResident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in jobs:
   for color in j['color_order']:
    order=m['arena_arms'][:];random.Random(2026112983200+seed*100+j['id']*2+int(color==1)).shuffle(order);ep={}
    for name in order:
     r=play(s,ev,j,seed,color,name,p,m,doc,ref,joint);ep[name]=r;ct['games']+=1;ct['moves']+=len(r['rows']);ct['physical']+=r['actual_nn']
    f.write(json.dumps(ep,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 assert ev.rows==s.checked==ct['physical'];ct['feature_rows']=s.checked;ct['leaf_rows']=s.deep
 print('ARENA',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main():
 p,m=frozen();jobs=[j for j in p['jobs'] if j['split']=='ARENA'];args=[(s,i,jobs[i::2]) for s in p['seeds'] for i in range(2)]
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=collections.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['games']==len(jobs)*len(p['seeds'])*2*len(m['arena_arms'])
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN83.json'),runner=sha(D/'arena83.py'),collect=sha(D/'collect83.py'),policy=sha(D/'policy83.py'),bridge=sha(D/'bridge83.py'),model=sha(D/'MODEL83.json'),binary=p['binary_sha256'])
 (T/'ARENA_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('ARENA',dict(ct),flush=True)
if __name__=='__main__':main()
