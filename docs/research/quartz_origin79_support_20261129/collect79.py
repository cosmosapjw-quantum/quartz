"""Native identical-prefix program bank plus two independently constructed forced-child reference trees."""
from plan79 import D,ROOT,P78,P77,P76,P75,T,sha,read
import sys,os,time,random,json,gzip,collections,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
sys.path.insert(0,str(P78))
from collect78 import Resident,load_eval,from_history,won,FULL,Node,proof,inputs,qsearch,outcome,compact,native58,b
from policy79 import reply_index,cell,contrast
def setup():
 p=read(D/'PLAN79.json');assert sha(T/'mcts_demo')==p['binary_sha256']
 for f,h in p['refs'].items():assert sha(ROOT/f)==h
 for m in p['models'].values():assert sha(m['path'])==m['sha256']
 return p
def reference(ev,h,m,lo,hi,caps,mode):
 t=time.perf_counter_ns();cpu=time.process_time_ns();n0=ev.rows
 def exact(v,source):
  assert lo<=v<=hi
  return dict(source=source,mode=mode,values=[dict(leader=v,weighted=v,maximum=v) for _ in caps],trace=[],calls=0,cpu_ns=time.process_time_ns()-cpu,wall_ns=time.perf_counter_ns()-t)
 if lo==hi:return exact(lo,'root_bound')
 a,bb=from_history(h+[m]);side=1-2*(len(h)%2);p=-side
 if won(a) or won(bb) or a|bb==FULL:return exact(1 if (side==1 and won(a)) or (side==-1 and won(bb)) else 0,'terminal')
 pr=proof(a,bb) if p==1 else proof(bb,a)
 if pr['interval'][0]==pr['interval'][1]:return exact(-pr['interval'][0],'child_bound')
 root=Node(a,bb,p);_,term=root.expand(ev);assert not term
 values=[];trace=[];terminals=0
 for it in range(1,caps[-1]+1):
  node=root;path=[]
  while node.legal is not None:
   i=reply_index(node.n) if mode=='BAL' and node is root else node.select()
   path.append((node,i));node=node.descend(i)
  val,term=node.expand(ev);terminals+=int(term)
  for parent,i in reversed(path):val=-val;parent.n[i]+=1;parent.w[i]+=val
  if it in caps:
   n=list(map(int,root.n));w=list(map(float,root.w));legal=list(map(int,root.legal));assert sum(n)==it
   idx=max(range(len(n)),key=lambda i:(n[i],-i));q=[w[i]/n[i] for i in range(len(n)) if n[i]]
   if mode=='BAL':assert min(n)==it//len(n) and max(n)-min(n)<=1
   raw=dict(leader=-w[idx]/n[idx],weighted=-sum(w)/it,maximum=-max(q))
   values.append({k:max(lo,min(hi,v)) for k,v in raw.items()})
   trace.append(dict(cap=it,legal=legal,n=n,w=w,leader=legal[idx],leader_n=n[idx],min_n=min(n),terminal=terminals,nn=ev.rows-n0,raw=raw))
 assert ev.rows-n0==1+caps[-1]-terminals
 return dict(source='child_search',mode=mode,values=values,trace=trace,calls=ev.rows-n0,cpu_ns=time.process_time_ns()-cpu,wall_ns=time.perf_counter_ns()-t)
def pair(ev,h,a,bd,caps):
 return {m:reference(ev,h,a,*bd,caps,m) for m in ('PUCT','BAL')}
def target(ref,i):return [ref['PUCT']['values'][i]['leader'],ref['BAL']['values'][i]['maximum']]
def one(s,ev,j,seed,p,doc,ref,joint):
 h=list(j['opening']);e0=ev.rows;screen=[];pre=None
 for it in range(p['scan_plies']+1):
  if outcome(h) is not None:break
  r,c,m=qsearch(s,h,p['arms'],'C0',doc,ref,joint)
  pp=r.get('resident76',{}).get('prefix');screen.append(dict(history=h.copy(),kind=r['kind'],safe=len(pp['safe']) if pp else 0,nn=r['actual_nn']))
  if pp and len(pp['safe'])>=2:pre=pp;break
  if it==p['scan_plies']:break
  r=s.search(h,False);h.append(r['move']);screen[-1].update(baseline_nn=r['actual_nn'],baseline_move=r['move'])
 scr=ev.rows-e0;assert scr==sum(x['nn']+x.get('baseline_nn',0) for x in screen)
 z=dict(job=j,seed=seed,screen=screen,screen_nn=scr,eligible=pre is not None,history=h)
 if pre is None:return z
 order=sorted(p['arms']);random.Random(2026112979000+seed*1000+j['id']).shuffle(order)
 rr={};start=ev.rows
 for name in order:
  r,c,m=qsearch(s,h,p['arms'],name,doc,ref,joint);assert c is not None and r['resident76']['prefix']==pre
  rr[name]=compact(r,c,m)
 calls=ev.rows-start;assert calls==sum(x['result']['actual_nn'] for x in rr.values())
 for a,d in [('C0','U8'),('U8','U12'),('U12','U16')]:
  x=rr[a]['result']['resident76']['paths'];y=rr[d]['result']['resident76']['paths'];assert y[:len(x)]==x
 bd={m:(l,u) for m,l,u in pre['bounds']};acts=sorted({x['chosen'] for x in rr.values()})
 start=ev.rows;refs={str(a):pair(ev,h,a,bd[a],p['reference_caps']) for a in acts}
 rc=ev.rows-start;assert rc==sum(x['calls'] for a in refs.values() for x in a.values())
 base=rr['C0']['chosen'];v0=target(refs[str(base)],1);bc=rr['C0']['result']['actual_nn']
 for a,x in rr.items():
  vv=target(refs[str(x['chosen'])],1);x['gain']=contrast(vv,v0);x['extra']=max(0,x['result']['actual_nn']-bc);x['changed']=x['chosen']!=base
 z.update(prefix=pre,bin=cell(rr['C0']['decision']['ranks']),arms=rr,reference=refs,program_nn=calls,reference_nn=rc,order=order)
 return z
def worker(args):
 mode,seed,i,jobs=args;native58.T=T;p=setup();doc,ref,joint=inputs();ev=load_eval(seed)
 path=T/f'{mode}_{seed}_{i}.jsonl.gz';assert not path.exists();ct=collections.Counter()
 with Resident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in jobs:
   z=one(s,ev,j,seed,p,doc,ref,joint);f.write(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
   ct['scanned']+=1;ct['eligible']+=z['eligible'];ct['screen_nn']+=z['screen_nn'];ct['program_nn']+=z.get('program_nn',0);ct['reference_nn']+=z.get('reference_nn',0);ct['programs']+=len(z.get('arms',{}));ct['reference_actions']+=len(z.get('reference',{}))
 assert ev.rows==ct['screen_nn']+ct['program_nn']+ct['reference_nn']
 print(mode,seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main(mode):
 p=setup()
 if mode=='SMOKE':
  jobs=[dict(id=10000,opening=[0,8,25,40],family=[0,8,25,40],geometry='smoke',split='SMOKE')];tasks=[(mode,101,0,jobs)]
 else:
  assert mode in ('TRAIN','CAL','TEST')
  jobs=[j for j in p['jobs'] if j['split']==mode];tasks=[(mode,s,i,jobs[i::2]) for s in p['seeds'] for i in range(2)]
 if mode=='SMOKE':fs=[worker(tasks[0])]
 else:
  with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,tasks))
 ct=collections.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['scanned']==len(jobs)*(1 if mode=='SMOKE' else len(p['seeds']))
 if mode=='SMOKE':assert ct['eligible']==1
 lock=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN79.json'),runner=sha(D/'collect79.py'),policy=sha(D/'policy79.py'),binary=p['binary_sha256'])
 (T/f'{mode}_LOCK.json').write_text(json.dumps(lock,indent=2,sort_keys=True)+'\n');print(mode,dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
