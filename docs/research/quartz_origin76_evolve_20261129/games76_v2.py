from plan76 import D,T,P,PANELS,ARMS,sha,read
from eval76 import Resident,load_eval,from_history,won,FULL
from budget76 import config,choose,readout,update,FEATURES
import json,gzip,sys,collections as C,random,multiprocessing as mp,time
from concurrent.futures import ProcessPoolExecutor
def configs(mode):
 if mode.startswith('G'):
  c={p['id']:config(p['genes']) for p in read(D/('POP'+mode[1:]+'.json'))}
  c.update(U8=config((),8,False))
  if mode=='G0':c.update(C0=config((),4,False))
  return c
 sel=read(D/'WINNER.json');g=sel['genes'];b=[x for x in g if x in FEATURES or x=='DUAL']
 if mode=='CAL':
  c={'U8':config((),8,False)}
  for t in (6,8,10):c.update({f'AD{t}':config(g,t),f'UM{t}':config(g,t,False),f'BO{t}':config(b,t)})
  return c
 cal=read(D/'CALIBRATION.json')['targets']
 return dict(C0=config((),4,False),U8=config((),8,False),UM=config(g,cal['UM'],False),BO=config(b,cal['BO']),AD=config(g,cal['AD']))
def play(s,ev,start,color,policy,cfg,doc,ref):
 h=list(start);rows=[];lam=.5;e0=ev.rows
 while True:
  a,b=from_history(h);w=1 if won(a) else -1 if won(b) else 0 if a|b==FULL else None
  if w is not None:break
  side=1-2*(len(h)%2);q=side==color
  if q:
   r,c=s.resident(h,lambda p:choose(p,doc,ref,cfg,lam))
   t=time.perf_counter_ns();cpu=time.process_time_ns();m=r['move']
   if c is not None:
    m=readout(r,c);lam1=update(cfg,lam,r['visits']);r['budget76']=dict(decision=c,chosen=m,next_price=lam1);lam=lam1
   r['cpu_ns']+=time.process_time_ns()-cpu;r['wall_ns']+=time.perf_counter_ns()-t
  else:r=s.search(h,False);m=r['move']
  assert r['history']==h and m not in h and 0<=m<49
  r.update(arm='Q' if q else 'B',player=side,ply=len(h),played=m);rows.append(r);h.append(m)
 g=dict(policy=policy,config=cfg,history=h,rows=rows,winner=w,score2=1+color*w,actual_nn=sum(r['actual_nn'] for r in rows),nn=sum(r['nn'] for r in rows))
 assert ev.rows-e0==g['actual_nn'];return g
def worker(arg):
 mode,seed,i,js,cfgs=arg;ev=load_eval(seed);path=T/f'{mode}_{seed}_{i}.jsonl.gz';assert not path.exists();ct=C.Counter();doc=read(P/'MODEL.json')['O73'];ref=read(D/'REFERENCE.json')['features']
 with Resident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in js:
   for color in j['color_order']:
    g0={};order=sorted(cfgs);random.Random(2026112976000+seed*100+j['id']*2+int(color==1)+sum(map(ord,mode))).shuffle(order)
    for arm in order:
     g=play(s,ev,j['opening'],color,arm,cfgs[arm],doc,ref);g.update(job=j,color=color,seed=seed);g0[arm]=g;ct['games']+=1;ct['moves']+=len(g['rows']);ct['physical']+=g['actual_nn'];ct['logical']+=g['nn']
    f.write(json.dumps(g0,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 assert ev.rows==ct['physical']
 print(mode,'SHARD',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main(mode):
 p=read(D/'PLAN.json');lock=read(D/'BINARY_LOCK.json');assert sha(T/'mcts_demo')==lock['binary_sha256'];assert lock['plan_sha256']==sha(D/'PLAN.json')
 if mode=='SMOKE':
  cfgs={'C0':config((),4,False),'U8':config((),8,False),'TEST':config(['GAP','DUAL','NOVEL','FISH','FRONT','RETAIN'])};panel='DEV'
  js=[j for j in p['jobs'] if j['panel']==panel][:1];tasks=[(mode,101,0,js,cfgs)]
 else:
  cfgs=configs(mode);panel='DEV' if mode.startswith('G') else mode;js=[j for j in p['jobs'] if j['panel']==panel];tasks=[(mode,s,i,js[i::2],cfgs) for s in PANELS[panel] for i in range(2) if js[i::2]]
 random.Random(202611297601+sum(map(ord,mode))).shuffle(tasks)
 if len(tasks)==1:fs=[worker(tasks[0])]
 else:
  with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,tasks))
 ct=C.Counter()
 for m in fs:ct.update(m['counts'])
 exp=2*sum(len(j) for _,_,_,j,_ in tasks)*len(cfgs);assert ct['games']==exp
 o=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN.json'),source=sha(D/'games76_v2.py'),eval_source=sha(D/'eval76.py'),policy_source=sha(D/'budget76.py'),binary=lock['binary_sha256'],reference=sha(D/'REFERENCE.json'),model=sha(P/'MODEL.json'),configs=cfgs)
 (T/(mode+'_LOCK.json')).write_text(json.dumps(o,indent=2,sort_keys=True)+'\n');print(mode,dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
