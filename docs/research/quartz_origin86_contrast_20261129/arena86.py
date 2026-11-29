from paths86 import D,T,P85,P84,P83,read,sha
from collect86 import setup,inputs,load_eval,outcome,native58,b
from bridge86 import PairResident
from policy78 import program
from arena85 import search as search85
from pair86 import free,observe,trace
from stop86 import from_pre,select,continuation,choose,pre_score,read_score,score,xvec
from kg84 import projected,argmax
from action83 import pool
from readout86 import native
import time,json,gzip,random,collections,multiprocessing as mp,numpy as np
from concurrent.futures import ProcessPoolExecutor
def frozen():
 p=setup();m=read(D/'MODEL86.json');old85=read(P85/'MODEL85.json');old84=read(P84/'MODEL84.json');old83=read(P83/'MODEL83.json')
 for k,f in [('plan',D/'PLAN86.json'),('binary',D/'BINARY86.json'),('history',D/'HIST86.json.gz'),('fit',D/'fit86.py'),('policy',D/'stop86.py'),('old85_model',P85/'MODEL85.json'),('old84_model',P84/'MODEL84.json'),('old83_model',P83/'MODEL83.json'),('train_lock',T/'TRAIN_LOCK.json'),('cal_lock',T/'CAL_LOCK.json')]:assert m[k]==sha(f)
 assert sha(T/'libreadout84.so')==read(D/'BINARY86.json')['readout']
 assert len(m['arena_arms'])==len(set(m['arena_arms']))
 return p,m,old85,old84,old83
def decision(pre,doc,ref,joint,arms,g,seed):
 base=b.choose(pre,doc,ref,b.config([],4,False),.5);f,ids,mu,K=free(pre,base,seed);spec=g['spec'];model=g['model']
 c=program(base,arms['C0'],joint,.5);c.update(free86=f,ids86=ids,initial86=f,follow86=[])
 if spec['op']=='REFIT':
  mm,kk=projected(model['refit'],pre,base,seed,ids);c['initial86']=argmax(ids,mm,base['anchor']);return c
 if spec['op']=='FREE':return c
 prs=[from_pre(pre,base,seed,f,a,ids,mu,K) for a in ids if a!=f];t=select(model,prs,spec)
 c['pre_scores86']={str(r['b']):pre_score(model,r,spec) for r in prs}
 if t is not None:
  c.update(visits=7,genes=[],pair86=[f,t],row86=next(r for r in prs if r['b']==t))
 return c
def on_mid(pre,c,mid,g):
 row=c['row86'];k=mid['k'];row['trace'][str(k)]=observe(pre,c['pair86'],mid)
 go=continuation(g['model'],row,k,g['spec'])
 c['follow86'].append(dict(k=k,go=go,read=read_score(g['model'],row,k,g['spec']),gain=score(g['model'].get('gain',{}).get(str(k)),xvec(row,k,g['spec'])) if g['spec']['op'] in ('ADAPT','FORCEADAPT') else None))
 return go
def search(s,h,arms,name,doc,ref,joint,m,old85,old84,old83,seed):
 a=m['aliases'].get(name,name)
 if a not in m['grammars']:
  nm={'VX2':'CHOSEN','TRACE85':'TRACE'}.get(a,a)
  # prior Origin85 aliases are used only for explicitly chosen old controls
  return search85(s,h,arms,nm,doc,ref,joint,old85,old84,old83,seed)
 g=m['grammars'][a];r,c=s.resident(h,lambda p:decision(p,doc,ref,joint,arms,g,seed),lambda p,c,mid:on_mid(p,c,mid,g))
 cpu=time.process_time_ns();wall=time.perf_counter_ns();gate=None;mv=r['move']
 if c is not None:
  pre=r['resident76']['prefix'];mv=c['initial86'];k=0;val=None;tg=None
  if 'pair86' in c:
   tg=trace(pre,r,c['pair86']);row=c['row86'];assert all(row['trace'][k]==tg[k] for k in row['trace']);row['trace']=tg;k=len(tg)
   val=read_score(g['model'],row,k,g['spec']);mv=c['pair86'][1] if val>0 else c['pair86'][0]
  elif g['spec']['op']=='REFIT':
   sp=g['spec'];mm,sc=native(g['model']['refit'],pre,c,seed,0,dict(pool='UNION',groups=sp['groups'],gate='MEAN'),.01);assert mv==mm
  gate=dict(decision=c,grammar=a,chosen=mv,k=k,read=val,trace=tg,changed=mv!=c['anchor'],switched=mv!=c['free86'],physical_extra=r['actual_nn']-pre['physical'])
  assert mv in pre['safe'] and gate['physical_extra']>=0
 r['cpu_ns']+=time.process_time_ns()-cpu;r['wall_ns']+=time.perf_counter_ns()-wall
 assert mv not in h and 0<=mv<49 and r['history']==h
 return r,mv,'voc86',gate
def play(s,ev,j,seed,color,name,p,m,old85,old84,old83,doc,ref,joint):
 h=j['opening'].copy();rows=[];e0=ev.rows
 while outcome(h) is None:
  side=1-2*(len(h)%2);q=side==color
  if q:
   r,mv,key,g=search(s,h,p['arms'],name,doc,ref,joint,m,old85,old84,old83,seed)
   if g is not None:r[key]=g
  else:r=s.search(h,False);mv=r['move']
  assert r['history']==h and mv not in h and 0<=mv<49
  r.update(arm='Q' if q else 'B',player=side,ply=len(h),played=mv);rows.append(r);h.append(mv)
 w=outcome(h);z=dict(arm=name,job=j,seed=seed,color=color,history=h,rows=rows,winner=w,score2=1+color*w,actual_nn=sum(r['actual_nn'] for r in rows))
 assert ev.rows-e0==z['actual_nn'];return z
def worker(arg):
 seed,i,jobs=arg;native58.T=T;p,m,old85,old84,old83=frozen();doc,ref,joint=inputs();ev=load_eval(seed)
 path=T/f'ARENA_{seed}_{i}.jsonl.gz';assert not path.exists();ct=collections.Counter()
 with PairResident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in jobs:
   for color in j['color_order']:
    order=m['arena_arms'][:];random.Random(2026112986200+seed*100+j['id']*2+int(color==1)).shuffle(order);ep={}
    for name in order:
     r=play(s,ev,j,seed,color,name,p,m,old85,old84,old83,doc,ref,joint);ep[name]=r;ct['games']+=1;ct['moves']+=len(r['rows']);ct['physical']+=r['actual_nn']
    f.write(json.dumps(ep,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 assert ev.rows==s.checked==ct['physical'];ct['feature_rows']=s.checked;ct['leaf_rows']=s.deep
 print('ARENA',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main():
 p,m,*_=frozen();jobs=[j for j in p['jobs'] if j['split']=='ARENA'];args=[(s,i,jobs[i::2]) for s in p['seeds'] for i in range(2)]
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=collections.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['games']==len(jobs)*len(p['seeds'])*2*len(m['arena_arms'])
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN86.json'),runner=sha(D/'arena86.py'),collect=sha(D/'collect86.py'),policy=sha(D/'stop86.py'),bridge=sha(D/'bridge86.py'),model=sha(D/'MODEL86.json'),binary=read(D/'BINARY86.json')['binary'])
 (T/'ARENA_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('ARENA',dict(ct),flush=True)
if __name__=='__main__':main()
