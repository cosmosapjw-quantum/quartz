from paths89 import D,ROOT,P80,P78,T,read,sha
import os,sys,time,json,gzip,random,collections,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
sys.path.insert(0,str(P80))
from collect80 import continuation,label
from collect78 import Resident,load_eval,inputs,qsearch,outcome,compact,native58,b
from policy82 import evidence,context,prefix_move,PREFIX
from bridge89 import PrefixResident as HistoryResident
from action83 import pool,snapshot
from kg84 import observation
from sensors85 import trace
from early87 import clean,margin,support,frozen_move
from rescue88 import expanded
def setup():
 p=read(D/'PLAN89.json');assert sha(T/'mcts_demo')==read(D/'BINARY89.json')['binary'] and sha(T/'mcts_frozen88')==p['binary_sha256']
 for f,h in p['refs'].items():assert sha(ROOT/f)==h
 for m in p['models'].values():assert sha(m['path'])==m['sha256']
 return p
def screen(s,ev,j,p,doc,ref,joint):
 h=j['start'].copy();e0=ev.rows;rr=[];eligible={}
 while len(h)<=p['scan_max_ply'] and outcome(h) is None:
  r,dd=s.early(h,lambda x:(False,x['incumbent']));z=r.get('prefix87',{}).get('trace',[]);phase='early' if len(h)<p['late_cut'] else 'late'
  q=z[0] if z and len(z[0]['safe'])>=2 else None
  x=dict(history=h.copy(),phase=phase,kind=r['kind'],safe=len(q['safe']) if q else 0,nn=r['actual_nn'],margin=margin(q) if q else None,selected=False,roles=[],receipt=r)
  rr.append(x)
  if q:
   eligible.setdefault(phase,[]).append((len(rr)-1,q))
  if len(h)==p['scan_max_ply']:break
  r=s.search(h,False);a=r['move'];x.update(baseline_move=a,baseline_nn=r['actual_nn']);h.append(a)
 selected=[]
 for phase,v in eligible.items():
  i,q=v[0];ii,qq=min(v,key=lambda t:(margin(t[1]),t[0]))
  rr[i]['roles'].append('natural');rr[ii]['roles'].append('stress')
  for ix,snap in sorted({i:q,ii:qq}.items()):
   rr[ix]['selected']=True;selected.append((rr[ix]['history'],snap,rr[ix]['roles']))
 assert ev.rows-e0==sum(x['nn']+x.get('baseline_nn',0) for x in rr)
 return rr,selected,ev.rows-e0
def root(s,ev,h,pre,j,seed,p,doc,ref,joint,roles):
 early,dd=s.early(h,lambda x:(x['k']<4,x['incumbent']));ss={str(x['k']):x for x in early['prefix87']['trace']};assert ss['0']==pre;pre=clean(ss['4']);arms=p['arms'];order=sorted(arms);random.Random(2026113089000+seed*1000+j['id']*100+len(h)).shuffle(order)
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
 anchor=rr['C0']['chosen'];assert early['prefix87']['trace'][-1]['paths']==rr['C0']['result']['resident76']['paths'] and early['actual_nn']==rr['C0']['result']['actual_nn']
 n0=ev.rows;acts=sorted({x['chosen'] for x in rr.values()}|set(pool(pre,anchor))|set(pool(snapshot(pre,rr['U8']['result']),anchor))|{a for x in ss.values() for a in expanded(x,'EXPAND')}|{frozen_move(ss['4'],seed,doc,ref,b,k) for k in ('KX5','VX2')});cont={};assert set(acts)<=set(pre['safe'])
 for a in acts:cont[str(a)]={mode:continuation(s,ev,h,a,p,arms,doc,ref,joint,mode) for mode in p['continuation']}
 rc=ev.rows-n0;assert rc==sum(x['nn'] for q in cont.values() for x in q.values())
 label(rr,cont,p)
 for a in rr.values():assert (a['evidence']==0)==(not a['changed'])
 return dict(job=j,seed=seed,history=h,roles=roles,prefix=pre,bin=context(pre,rr['C0']['decision']),arms=rr,continuations=cont,program_nn=calls,continuation_nn=rc,order=order,early=early,stages=ss,early_nn=early['actual_nn'])
def worker(arg):
 mode,seed,i,jobs=arg;native58.T=T;p=setup();doc,ref,joint=inputs();ev=load_eval(seed)
 path=T/f'{mode}_{seed}_{i}.jsonl.gz';assert not path.exists();ct=collections.Counter()
 with HistoryResident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in jobs:
   scr,ss,snn=screen(s,ev,j,p,doc,ref,joint)
   rs=[root(s,ev,h,pre,j,seed,p,doc,ref,joint,roles) for h,pre,roles in ss]
   x=dict(job=j,seed=seed,screen=scr,screen_nn=snn,roots=rs)
   f.write(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
   ct['screened']+=1;ct['eligible']+=len(rs);ct['screen_nn']+=snn
   for r in rs:
    ct['early_nn']+=r['early_nn'];ct['stage_views']+=len(r['stages']);ct['programs']+=len(r['arms']);ct['program_nn']+=r['program_nn'];ct['continuation_nn']+=r['continuation_nn'];ct['actions']+=len(r['continuations']);ct['continuations']+=sum(len(q) for q in r['continuations'].values());ct['continuation_moves']+=sum(len(x['rows']) for q in r['continuations'].values() for x in q.values())
 assert ev.rows==s.checked==ct['screen_nn']+ct['program_nn']+ct['continuation_nn']+ct['early_nn'];ct['feature_rows']=s.checked;ct['leaf_rows']=s.deep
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
 lock=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN89.json'),runner=sha(D/'collect89.py'),policy=sha(D/'bridge89.py'),binary=read(D/'BINARY89.json')['binary'])
 (T/f'{mode}_LOCK.json').write_text(json.dumps(lock,indent=2,sort_keys=True)+'\n');print(mode,dict(ct),flush=True)
if __name__=='__main__':run(sys.argv[1])
