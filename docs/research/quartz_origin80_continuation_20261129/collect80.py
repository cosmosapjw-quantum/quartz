"""Native common-prefix candidate interventions and terminal forced-action continuations."""
from plan80 import D,ROOT,P79,P78,P77,P76,T,read,sha
import os,sys,time,json,gzip,random,collections,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
sys.path.insert(0,str(P78))
from collect78 import Resident,load_eval,from_history,won,FULL,inputs,qsearch,outcome,compact,native58,b
from policy80 import payoff_contrast,cell
def setup():
 p=read(D/'PLAN80.json');assert sha(T/'mcts_demo')==p['binary_sha256']
 for f,h in p['refs'].items():assert sha(ROOT/f)==h
 for m in p['models'].values():assert sha(m['path'])==m['sha256']
 return p
def full_arms(p):
 z=read(D/'GA80.json');assert z['plan']==sha(D/'PLAN80.json') and z['train_lock']==sha(T/'TRAIN_LOCK.json')
 assert z['input_sha256']==sha(D/'GA_INPUT80.json') and len(z['children'])==p['ga_children']
 out=dict(p['arms'])
 for c in z['children']:
  assert c['id'] not in out
  out[c['id']]=dict(genes=c['genes'],adaptive=True,mode='ORIGINAL',target=8)
 return out
def raw_file(path):
 with gzip.open(path,'rt') as f:
  for line in f:yield json.loads(line)
def ply(r,m,side,kind,c=None):
 z=dict(move=m,player=side,role=kind,kind=r['kind'],nn=r['actual_nn'],cpu_ns=r['cpu_ns'],wall_ns=r['wall_ns'])
 if c is not None:z.update(cap=c['visits'],anchor=c['anchor'],program=c.get('program78',c.get('program80')),native_move=r['move'])
 return z
def continuation(s,ev,h,m,p,arms,doc,ref,joint,mode):
 actor=1-2*(len(h)%2);hh=h+[m];e0=ev.rows;rr=[]
 while True:
  w=outcome(hh)
  if w is not None:break
  side=1-2*(len(hh)%2)
  if side==actor:
   r,c,a=qsearch(s,hh,arms,mode,doc,ref,joint);rr.append(ply(r,a,side,'Q',c))
  else:
   r=s.search(hh,False);a=r['move'];rr.append(ply(r,a,side,'B'))
  assert r['history']==hh and a not in hh and 0<=a<49;hh.append(a)
 z=dict(mode=mode,forced=m,actor=actor,history=hh,winner=w,payoff=actor*w,rows=rr,nn=sum(x['nn'] for x in rr),cpu_ns=sum(x['cpu_ns'] for x in rr),wall_ns=sum(x['wall_ns'] for x in rr))
 assert ev.rows-e0==z['nn'];return z
def label(arms,cont,p):
 base=arms['C0']['chosen'];bc=arms['C0']['result']['actual_nn'];v0=[cont[str(base)][k]['payoff'] for k in p['continuation']]
 for name,x in arms.items():
  v=[cont[str(x['chosen'])][k]['payoff'] for k in p['continuation']]
  ds,g=payoff_contrast(v,v0);x.update(delta=ds,gain=g,changed=x['chosen']!=base,extra=max(0,x['result']['actual_nn']-bc))
def screen(s,ev,j,p,doc,ref,joint):
 h=j['start'].copy();e0=ev.rows;rr=[];selected=[];phases=set()
 while len(h)<=p['scan_max_ply'] and outcome(h) is None:
  r,c,m=qsearch(s,h,p['arms'],'C0',doc,ref,joint);pre=r.get('resident76',{}).get('prefix')
  phase='early' if len(h)<p['late_cut'] else 'late'
  eligible=pre is not None and len(pre['safe'])>=2
  chosen=eligible and phase not in phases
  x=dict(history=h.copy(),phase=phase,kind=r['kind'],safe=len(pre['safe']) if pre else 0,nn=r['actual_nn'],selected=chosen);rr.append(x)
  if chosen:
   selected.append((h.copy(),pre));phases.add(phase)
  if ('late' in phases) or len(h)==p['scan_max_ply']:break
  r=s.search(h,False);a=r['move'];x.update(baseline_move=a,baseline_nn=r['actual_nn']);h.append(a)
 assert ev.rows-e0==sum(x['nn']+x.get('baseline_nn',0) for x in rr)
 return rr,selected,ev.rows-e0
def root(s,ev,h,pre,j,seed,p,arms,doc,ref,joint):
 order=sorted(arms);random.Random(2026112980000+seed*1000+j['id']*100+len(h)).shuffle(order)
 rr={};n0=ev.rows
 for name in order:
  r,c,m=qsearch(s,h,arms,name,doc,ref,joint);assert c is not None and r['resident76']['prefix']==pre
  rr[name]=compact(r,c,m)
 calls=ev.rows-n0;assert calls==sum(x['result']['actual_nn'] for x in rr.values())
 for a,d in [('C0','U8'),('U8','U12'),('U12','U16')]:
  aa=rr[a]['result']['resident76']['paths'];bb=rr[d]['result']['resident76']['paths'];assert bb[:len(aa)]==aa
 ranks=rr['C0']['decision']['ranks'];n0=ev.rows;acts=sorted({x['chosen'] for x in rr.values()});cont={}
 for a in acts:cont[str(a)]={mode:continuation(s,ev,h,a,p,arms,doc,ref,joint,mode) for mode in p['continuation']}
 rc=ev.rows-n0;assert rc==sum(x['nn'] for q in cont.values() for x in q.values())
 label(rr,cont,p)
 return dict(job=j,seed=seed,history=h,prefix=pre,bin=cell(pre,ranks,'INFO'),tact=cell(pre,ranks,'TACT'),arms=rr,continuations=cont,program_nn=calls,continuation_nn=rc,order=order)
def worker(arg):
 mode,seed,i,jobs=arg;native58.T=T;p=setup();doc,ref,joint=inputs();ev=load_eval(seed)
 arms=p['arms'] if mode in ('SMOKE','TRAIN') else full_arms(p)
 path=T/f'{mode}_{seed}_{i}.jsonl.gz';assert not path.exists();ct=collections.Counter()
 with Resident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in jobs:
   scr,ss,snn=screen(s,ev,j,p,doc,ref,joint)
   rs=[root(s,ev,h,pre,j,seed,p,arms,doc,ref,joint) for h,pre in ss]
   x=dict(job=j,seed=seed,screen=scr,screen_nn=snn,roots=rs)
   f.write(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
   ct['screened']+=1;ct['eligible']+=len(rs);ct['screen_nn']+=snn
   for r in rs:
    ct['programs']+=len(r['arms']);ct['program_nn']+=r['program_nn'];ct['continuation_nn']+=r['continuation_nn'];ct['actions']+=len(r['continuations']);ct['continuations']+=sum(len(q) for q in r['continuations'].values());ct['continuation_moves']+=sum(len(x['rows']) for q in r['continuations'].values() for x in q.values())
 assert ev.rows==ct['screen_nn']+ct['program_nn']+ct['continuation_nn']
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
 lock=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN80.json'),runner=sha(D/'collect80.py'),policy=sha(D/'policy80.py'),binary=p['binary_sha256'],ga=sha(D/'GA80.json') if mode in ('CAL','TEST') else None)
 (T/f'{mode}_LOCK.json').write_text(json.dumps(lock,indent=2,sort_keys=True)+'\n');print(mode,dict(ct),flush=True)
def child_worker(f):
 native58.T=T;p=setup();arms=full_arms(p);new={k:v for k,v in arms.items() if k not in p['arms']};doc,ref,joint=inputs();seed=f['seed'];ev=load_eval(seed)
 source=T/f['file'];assert sha(source)==f['sha256'];dest=T/f'CHILD_{seed}_{f["shard"]}.jsonl.gz';assert not dest.exists();ct=collections.Counter()
 with Resident(ev,bin=T/'mcts_demo') as s,gzip.open(dest,'wt',compresslevel=3) as out:
  for x in raw_file(source):
   for r in x['roots']:
    h=r['history'];pre=r['prefix'];a0=r['arms']['C0'];rr={};n0=ev.rows
    for name in sorted(new):
     q,c,m=qsearch(s,h,arms,name,doc,ref,joint);assert c is not None and q['resident76']['prefix']==pre
     rr[name]=compact(q,c,m)
    pn=ev.rows-n0;assert pn==sum(x['result']['actual_nn'] for x in rr.values())
    n0=ev.rows;cont={};old=r['continuations']
    for a in sorted({x['chosen'] for x in rr.values()}):
     if str(a) not in old:cont[str(a)]={mode:continuation(s,ev,h,a,p,arms,doc,ref,joint,mode) for mode in p['continuation']}
    cn=ev.rows-n0;assert cn==sum(x['nn'] for q in cont.values() for x in q.values())
    both={'C0':dict(a0),**rr};label(both,{**old,**cont},p)
    out.write(json.dumps(dict(job_id=r['job']['id'],seed=seed,history=h,arms=rr,new_continuations=cont,program_nn=pn,continuation_nn=cn),sort_keys=True,separators=(',',':'))+'\n')
    ct['roots']+=1;ct['programs']+=len(rr);ct['program_nn']+=pn;ct['continuation_nn']+=cn;ct['new_actions']+=len(cont);ct['new_continuations']+=sum(len(q) for q in cont.values());ct['continuation_moves']+=sum(len(x['rows']) for q in cont.values() for x in q.values())
 assert ev.rows==ct['program_nn']+ct['continuation_nn']
 print('CHILD',seed,f['shard'],dict(ct),flush=True);return dict(file=dest.name,sha256=sha(dest),counts=dict(ct),source=f['file'],source_sha=f['sha256'])
def children():
 p=setup();lock=read(T/'TRAIN_LOCK.json');assert lock['plan']==sha(D/'PLAN80.json') and lock['runner']==sha(D/'collect80.py')
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(child_worker,lock['files']))
 ct=collections.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['roots']==lock['counts']['eligible'] and ct['programs']==ct['roots']*p['ga_children']
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN80.json'),ga=sha(D/'GA80.json'),train_lock=sha(T/'TRAIN_LOCK.json'),runner=sha(D/'collect80.py'),policy=sha(D/'policy80.py'))
 (T/'CHILD_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('CHILD',dict(ct),flush=True)
if __name__=='__main__':
 mode=sys.argv[1];children() if mode=='CHILD' else run(mode)
