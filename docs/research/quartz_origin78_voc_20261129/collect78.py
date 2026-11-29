from plan78 import D,ROOT,P77,P76,P75,T,sha,read
import sys,os,random,json,gzip,time,collections,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
sys.path.insert(0,str(P76));sys.path.insert(0,str(P77))
from eval76 import Resident,load_eval,from_history,won,FULL
import native58,budget76 as b
from k46_engine import Node,proof
from policy78 import decide,cell,robust_gain
def setup():
 p=read(D/'PLAN78.json');assert sha(T/'mcts_demo')==p['binary_sha256']
 for f,h in p['refs'].items():assert sha(ROOT/f)==h
 for m in p['models'].values():assert sha(m['path'])==m['sha256']
 return p
def inputs():
 return read(P75/'MODEL.json')['O73'],read(P76/'REFERENCE.json')['features'],read(P77/'ARCHIVE77.json')['rank_reference']
def qsearch(s,h,arms,name,doc,ref,joint,model=None):
 r,c=s.resident(h,lambda pre:decide(pre,doc,ref,joint,arms,name,model))
 t=time.perf_counter_ns();cpu=time.process_time_ns()
 move=b.readout(r,c) if c is not None else r['move']
 r['cpu_ns']+=time.process_time_ns()-cpu;r['wall_ns']+=time.perf_counter_ns()-t
 assert move not in h and 0<=move<49 and r['history']==h
 if c is not None:assert move in r['resident76']['prefix']['safe']
 return r,c,move
def outcome(h):
 a,bb=from_history(h)
 return 1 if won(a) else -1 if won(bb) else 0 if a|bb==FULL else None
def ref_action(ev,h,m,lo,hi,caps):
 t=time.perf_counter_ns();cpu=time.process_time_ns();n0=ev.rows
 # Bounds are taken from the native certified root. Any point bound is exact under this rule.
 if lo==hi:
  return dict(values=[lo,lo],raw=[lo,lo],source='root_bound',calls=0,cpu_ns=time.process_time_ns()-cpu,wall_ns=time.perf_counter_ns()-t,trace=[])
 a,bb=from_history(h+[m]);side=1-2*(len(h)%2);p=-side
 if won(a) or won(bb) or a|bb==FULL:
  v=1 if (side==1 and won(a)) or (side==-1 and won(bb)) else 0
  assert lo<=v<=hi
  return dict(values=[v,v],raw=[v,v],source='terminal',calls=0,cpu_ns=time.process_time_ns()-cpu,wall_ns=time.perf_counter_ns()-t,trace=[])
 # Separate Python proof and search, independent of native search code, same evaluator.
 pr=proof(a,bb) if p==1 else proof(bb,a)
 if pr['interval'][0]==pr['interval'][1]:
  raw=-pr['interval'][0];v=max(lo,min(hi,raw))
  assert v==raw
  return dict(values=[v,v],raw=[raw,raw],source='child_bound',calls=0,cpu_ns=time.process_time_ns()-cpu,wall_ns=time.perf_counter_ns()-t,trace=[],proof=pr['interval'])
 root=Node(a,bb,p);_,term=root.expand(ev);assert not term
 v=[];tr=[];terminals=0
 for it in range(1,caps[-1]+1):
  node=root;path=[]
  while node.legal is not None:
   i=node.select();path.append((node,i));node=node.descend(i)
  val,term=node.expand(ev);terminals+=int(term)
  for parent,i in reversed(path):val=-val;parent.n[i]+=1;parent.w[i]+=val
  if it in caps:
   i=int(root.n.argmax());assert root.n[i]>0 and int(root.n.sum())==it
   raw=-float(root.w[i]/root.n[i]);v.append(raw)
   tr.append(dict(cap=it,leader=int(root.legal[i]),n=int(root.n[i]),w=float(root.w[i]),visits=int(root.n.sum()),terminal=terminals,nn=ev.rows-n0))
 assert ev.rows-n0==1+caps[-1]-terminals
 return dict(values=[max(lo,min(hi,x)) for x in v],raw=v,source='child_puct',calls=ev.rows-n0,cpu_ns=time.process_time_ns()-cpu,wall_ns=time.perf_counter_ns()-t,trace=tr)
def compact(r,c,move):
 # retain complete engine receipt excluding shared immutable prefix
 rr=dict(r);z=dict(rr['resident76']);z.pop('prefix');rr['resident76']=z
 return dict(chosen=move,decision=c,result=rr)
def collect_one(s,ev,j,seed,p,doc,ref,joint):
 h=list(j['opening']);e0=ev.rows;screen=[];pre=None
 for it in range(p['scan_plies']+1):
  if outcome(h) is not None:break
  r,c,m=qsearch(s,h,p['arms'],'C0',doc,ref,joint)
  pp=r.get('resident76',{}).get('prefix')
  screen.append(dict(history=h.copy(),kind=r['kind'],safe=len(pp['safe']) if pp is not None else 0,nn=r['actual_nn']))
  if pp is not None and len(pp['safe'])>=2:pre=pp;break
  if it==p['scan_plies']:break
  r=s.search(h,False);h.append(r['move']);screen[-1]['baseline_nn']=r['actual_nn'];screen[-1]['baseline_move']=r['move']
 scr=ev.rows-e0;assert scr==sum(x['nn']+x.get('baseline_nn',0) for x in screen)
 z=dict(job=j,seed=seed,screen=screen,screen_nn=scr,eligible=pre is not None,history=h)
 if pre is None:return z
 order=sorted(p['arms']);random.Random(2026112978000+seed*1000+j['id']).shuffle(order)
 rows={};start=ev.rows
 for name in order:
  r,c,m=qsearch(s,h,p['arms'],name,doc,ref,joint)
  assert c is not None and r['resident76']['prefix']==pre
  rows[name]=compact(r,c,m)
 calls=ev.rows-start;assert calls==sum(x['result']['actual_nn'] for x in rows.values())
 # fixed caps are a nested deterministic trajectory, though measured by separate calls.
 for a,c in [('C0','U8'),('U8','U12'),('U12','U16')]:
  x=rows[a]['result']['resident76']['paths'];y=rows[c]['result']['resident76']['paths']
  assert y[:len(x)]==x
 bd={m:(l,u) for m,l,u in pre['bounds']};acts=sorted({x['chosen'] for x in rows.values()})
 start=ev.rows;references={str(a):ref_action(ev,h,a,*bd[a],p['reference_caps']) for a in acts}
 rc=ev.rows-start;assert rc==sum(x['calls'] for x in references.values())
 baseline=references[str(rows['C0']['chosen'])]['values'];bc=rows['C0']['result']['actual_nn']
 for a,x in rows.items():
  vv=references[str(x['chosen'])]['values'];x['gain']=robust_gain(vv,baseline);x['extra']=max(0,x['result']['actual_nn']-bc)
 z.update(prefix=pre,bin=cell(rows['C0']['decision']['ranks']),arms=rows,reference=references,program_nn=calls,reference_nn=rc,order=order)
 return z
def worker(args):
 mode,seed,i,jobs=args;native58.T=T;p=setup();doc,ref,joint=inputs();ev=load_eval(seed)
 path=T/f'{mode}_{seed}_{i}.jsonl.gz';assert not path.exists();ct=collections.Counter()
 with Resident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in jobs:
   r=collect_one(s,ev,j,seed,p,doc,ref,joint);f.write(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
   ct['scanned']+=1;ct['eligible']+=r['eligible'];ct['screen_nn']+=r['screen_nn'];ct['program_nn']+=r.get('program_nn',0);ct['reference_nn']+=r.get('reference_nn',0);ct['programs']+=len(r.get('arms',{}));ct['reference_actions']+=len(r.get('reference',{}))
 assert ev.rows==ct['screen_nn']+ct['program_nn']+ct['reference_nn']
 print(mode,seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main(mode):
 p=setup()
 if mode=='SMOKE':
  # Fixed separate development-only four-stone fixture; not used to fit or select.
  jobs=[dict(id=10000,opening=[0,8,25,40],family=[0,8,25,40],geometry='smoke',split='SMOKE')];tasks=[(mode,101,0,jobs)]
 else:
  assert mode in ('TRAIN','CAL','TEST')
  jobs=[j for j in p['jobs'] if j['split']==mode]
  tasks=[(mode,s,i,jobs[i::2]) for s in p['seeds'] for i in range(2)]
 if mode=='SMOKE':fs=[worker(tasks[0])]
 else:
  with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,tasks))
 ct=collections.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['scanned']==len(jobs)*(1 if mode=='SMOKE' else len(p['seeds']))
 if mode=='SMOKE':assert ct['eligible']==1,ct
 lock=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN78.json'),runner=sha(D/'collect78.py'),policy=sha(D/'policy78.py'),binary=p['binary_sha256'])
 (T/f'{mode}_LOCK.json').write_text(json.dumps(lock,indent=2,sort_keys=True)+'\n');print(mode,dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
