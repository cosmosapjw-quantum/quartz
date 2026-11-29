from paths86 import D,ROOT,P80,P78,T,read,sha
import os,sys,time,json,gzip,random,collections,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
sys.path.insert(0,str(P80))
from collect80 import screen,continuation,label
from collect78 import Resident,load_eval,inputs,qsearch,outcome,compact,native58,b
from policy82 import evidence,context,prefix_move,PREFIX
from bridge86 import PairResident as HistoryResident
from action83 import pool,snapshot
from kg84 import observation
from sensors85 import trace
from pair86 import free,trace as pair_trace
def setup():
 p=read(D/'PLAN86.json');assert sha(T/'mcts_demo')==read(D/'BINARY86.json')['binary'] and sha(T/'mcts_frozen85')==p['binary_sha256']
 for f,h in p['refs'].items():assert sha(ROOT/f)==h
 for m in p['models'].values():assert sha(m['path'])==m['sha256']
 return p
def root(s,ev,h,pre,j,seed,p,doc,ref,joint):
 arms=p['arms'];order=sorted(arms);random.Random(2026112986000+seed*1000+j['id']*100+len(h)).shuffle(order)
 rr={};n0=ev.rows
 for name in order:
  r,c,m=qsearch(s,h,arms,name,doc,ref,joint);assert c is not None and r['resident76']['prefix']==pre
  if name in PREFIX:m=prefix_move(pre,c['anchor'],name)
  rr[name]=compact(r,c,m);rr[name]['evidence']=evidence(r,c,m)
 calls=ev.rows-n0;assert calls==sum(x['result']['actual_nn'] for x in rr.values())
 for a,d in [('C0','U8'),('U8','U12'),('U12','U16')]:
  aa=rr[a]['result']['resident76']['paths'];bb=rr[d]['result']['resident76']['paths'];assert bb[:len(aa)]==aa
 for f in (0,1):
  for r in (0,1):
   x,y=(rr[f'F{f}{r}{t}'] for t in (0,1))
   assert x['result']['resident76']['paths']==y['result']['resident76']['paths'] and x['result']['actual_nn']==y['result']['actual_nn'] and x['result']['allocation65']['edges']==y['result']['allocation65']['edges']
 anchor=rr['C0']['chosen'];targets={};n0=ev.rows
 for a in pool(pre,anchor):
  if a==anchor:continue
  r,c=s.resident(h,lambda pr:dict(b.choose(pr,doc,ref,b.config([],4,False),.5),visits=8,genes=[],target84=a,trace85=True))
  assert r['resident76']['prefix']==pre and c['anchor']==anchor
  post=snapshot(pre,r)
  targets[str(a)]=dict(result=r,obs=observation(pre,post,a),extra=r['actual_nn']-pre['physical'],trace=trace(pre,r,a))
 tn=ev.rows-n0;assert tn==sum(v['result']['actual_nn'] for v in targets.values())
 pairs={};f,ids,mu,K=free(pre,rr['C0']['decision'],seed);n0=ev.rows
 for a in ids:
  if a==f:continue
  r,c=s.resident(h,lambda pr:dict(b.choose(pr,doc,ref,b.config([],4,False),.5),visits=7,genes=[],pair86=[f,a]),lambda pre,c,mid:True)
  assert r['resident76']['prefix']==pre and c['anchor']==anchor
  pairs[str(a)]=dict(result=r,trace=pair_trace(pre,r,[f,a]),extra=r['actual_nn']-pre['physical'])
 pn=ev.rows-n0;assert pn==sum(v['result']['actual_nn'] for v in pairs.values())
 n0=ev.rows;acts=sorted({x['chosen'] for x in rr.values()}|set(pool(pre,anchor))|set(pool(snapshot(pre,rr['U8']['result']),anchor)));cont={};assert set(acts)<=set(pre['safe'])
 for a in acts:cont[str(a)]={mode:continuation(s,ev,h,a,p,arms,doc,ref,joint,mode) for mode in p['continuation']}
 rc=ev.rows-n0;assert rc==sum(x['nn'] for q in cont.values() for x in q.values())
 label(rr,cont,p)
 for a in rr.values():assert (a['evidence']==0)==(not a['changed'])
 return dict(job=j,seed=seed,history=h,prefix=pre,bin=context(pre,rr['C0']['decision']),arms=rr,continuations=cont,program_nn=calls,continuation_nn=rc,order=order,targets=targets,target_nn=tn,pairs=pairs,pair_nn=pn,free=f)
def worker(arg):
 mode,seed,i,jobs=arg;native58.T=T;p=setup();doc,ref,joint=inputs();ev=load_eval(seed)
 path=T/f'{mode}_{seed}_{i}.jsonl.gz';assert not path.exists();ct=collections.Counter()
 with HistoryResident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in jobs:
   scr,ss,snn=screen(s,ev,j,p,doc,ref,joint)
   rs=[root(s,ev,h,pre,j,seed,p,doc,ref,joint) for h,pre in ss]
   x=dict(job=j,seed=seed,screen=scr,screen_nn=snn,roots=rs)
   f.write(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
   ct['screened']+=1;ct['eligible']+=len(rs);ct['screen_nn']+=snn
   for r in rs:
    ct['pairs']+=len(r['pairs']);ct['pair_nn']+=r['pair_nn'];ct['targets']+=len(r['targets']);ct['target_nn']+=r['target_nn'];ct['programs']+=len(r['arms']);ct['program_nn']+=r['program_nn'];ct['continuation_nn']+=r['continuation_nn'];ct['actions']+=len(r['continuations']);ct['continuations']+=sum(len(q) for q in r['continuations'].values());ct['continuation_moves']+=sum(len(x['rows']) for q in r['continuations'].values() for x in q.values())
 assert ev.rows==s.checked==ct['screen_nn']+ct['program_nn']+ct['continuation_nn']+ct['target_nn']+ct['pair_nn'];ct['feature_rows']=s.checked;ct['leaf_rows']=s.deep
 print(mode,seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct),seed=seed,shard=i)
def run(mode):
 p=setup()
 if mode=='SMOKE':
  jobs=[dict(id=10000,opening=[0,8,25,40],start=[0,8,25,40],family=[0,8,25,40],geometry='smoke',phase='natural',split='SMOKE')];args=[(mode,101,0,jobs)]
 else:
  assert mode in ('TRAIN','CAL','TEST')
  jobs=[j for j in p['jobs'] if j['split']==mode];args=[(mode,s,i,jobs[i::2]) for s in p['seeds'] for i in range(2)]
 if mode=='SMOKE':fs=[worker(args[0])]
 else:
  with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=collections.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['screened']==len(jobs)*(1 if mode=='SMOKE' else len(p['seeds']))
 if mode=='SMOKE':assert ct['eligible']>0
 lock=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN86.json'),runner=sha(D/'collect86.py'),policy=sha(D/'pair86.py'),binary=read(D/'BINARY86.json')['binary'])
 (T/f'{mode}_LOCK.json').write_text(json.dumps(lock,indent=2,sort_keys=True)+'\n');print(mode,dict(ct),flush=True)
if __name__=='__main__':run(sys.argv[1])
