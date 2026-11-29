from paths87 import D,T,P86,P85,P84,P83,read,sha
from collect87 import setup,inputs,load_eval,outcome,native58,b
from bridge87 import PrefixResident
from arena86 import search as oldsearch
from early87 import action,should_go,gain
import time,json,gzip,random,collections,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def frozen():
 p=setup();m=read(D/'MODEL87.json');old86=read(P86/'MODEL86.json');old85=read(P85/'MODEL85.json');old84=read(P84/'MODEL84.json');old83=read(P83/'MODEL83.json')
 for k,f in [('plan',D/'PLAN87.json'),('binary',D/'BINARY87.json'),('history',D/'HIST87.json.gz'),('fit',D/'fit87.py'),('policy',D/'early87.py'),('old86_model',P86/'MODEL86.json'),('old85_model',P85/'MODEL85.json'),('old84_model',P84/'MODEL84.json'),('train_lock',T/'TRAIN_LOCK.json'),('cal_lock',T/'CAL_LOCK.json')]:assert m[k]==sha(f)
 assert len(m['arena_arms'])==len(set(m['arena_arms']))
 return p,m,old86,old85,old84,old83
def search(s,h,arms,name,doc,ref,joint,m,old86,old85,old84,old83,seed):
 a=m['aliases'].get(name,name)
 if a not in m['grammars']:return oldsearch(s,h,arms,a,doc,ref,joint,old86,old85,old84,old83,seed)
 g=m['grammars'][a];sp=g['spec'];mm=g['model'];records=[]
 def decide(snap):
  mv=action(mm,snap,seed,sp,doc,ref,b);go=bool(should_go(mm,snap,seed,mv,sp));mv=int(mv)
  records.append(dict(k=snap['k'],move=mv,go=go,gain=gain(mm,snap,seed,mv) if sp['stop']=='ADAPT' else None));return go,mv
 r,dd=s.early(h,decide);v=None
 if dd:
  assert dd==[{k:z[k] for k in ('k','move','go')} for z in records]
  v=dict(grammar=a,decisions=records,k=records[-1]['k'],chosen=r['move'],physical=r['actual_nn'])
 return r,r['move'],'voc87',v
def play(s,ev,j,seed,color,name,p,m,old86,old85,old84,old83,doc,ref,joint):
 h=j['opening'].copy();rows=[];e0=ev.rows
 while outcome(h) is None:
  side=1-2*(len(h)%2);q=side==color
  if q:
   r,mv,key,g=search(s,h,p['arms'],name,doc,ref,joint,m,old86,old85,old84,old83,seed)
   if g is not None:r[key]=g
  else:r=s.search(h,False);mv=r['move']
  assert r['history']==h and mv not in h and 0<=mv<49
  r.update(arm='Q' if q else 'B',player=side,ply=len(h),played=mv);rows.append(r);h.append(mv)
 w=outcome(h);z=dict(arm=name,job=j,seed=seed,color=color,history=h,rows=rows,winner=w,score2=1+color*w,actual_nn=sum(r['actual_nn'] for r in rows))
 assert ev.rows-e0==z['actual_nn'];return z
def worker(arg):
 seed,i,jobs=arg;native58.T=T;p,m,old86,old85,old84,old83=frozen();doc,ref,joint=inputs();ev=load_eval(seed)
 path=T/f'ARENA_{seed}_{i}.jsonl.gz';assert not path.exists();ct=collections.Counter()
 with PrefixResident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in jobs:
   for color in j['color_order']:
    order=m['arena_arms'][:];random.Random(2026112987200+seed*100+j['id']*2+int(color==1)).shuffle(order);ep={}
    for name in order:
     r=play(s,ev,j,seed,color,name,p,m,old86,old85,old84,old83,doc,ref,joint);ep[name]=r;ct['games']+=1;ct['moves']+=len(r['rows']);ct['physical']+=r['actual_nn']
    f.write(json.dumps(ep,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
 assert ev.rows==s.checked==ct['physical'];ct['feature_rows']=s.checked;ct['leaf_rows']=s.deep
 print('ARENA',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main():
 p,m,*_=frozen();jobs=[j for j in p['jobs'] if j['split']=='ARENA'];args=[(s,i,jobs[i::2]) for s in p['seeds'] for i in range(2)]
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=collections.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['games']==len(jobs)*len(p['seeds'])*2*len(m['arena_arms'])
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN87.json'),runner=sha(D/'arena87.py'),collect=sha(D/'collect87.py'),policy=sha(D/'early87.py'),bridge=sha(D/'bridge87.py'),model=sha(D/'MODEL87.json'),binary=read(D/'BINARY87.json')['binary'])
 (T/'ARENA_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('ARENA',dict(ct),flush=True)
if __name__=='__main__':main()
