"""Original source A1 reconstruction and common-AZ opponent diagnostic.
Cache disabled. Original A1 vs original AZ ONLY; cross-pipeline C0/MEAN excluded after root feature mismatch. Same locked families, seed and budget. No historical equivalence claim."""
from plan81 import D,ROOT,T,read,sha,family
import sys,os,time,random,json,gzip,collections,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',QUARTZ_NO_COMPILE='1',QUARTZ_DISABLE_NN_CACHE='1',QUARTZ_SEARCH_STALL_TIMEOUT_S='30')
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
def plan():
 p=read(D/'PLAN81.json');cold=read(D/'A1_COLD81.json')
 assert all(r['status']=='EXECUTED' and r['physical_nn']==r['result']['realized_budget']['evaluator_calls'] and r['manifest']['benchmark_safe'] for r in cold['records'])
 prior=set()
 for file in sorted(D.parent.glob('quartz_*/PLAN*.json')):
  for j in read(file).get('jobs',[]):
   if isinstance(j,dict) and isinstance(j.get('opening'),list) and len(j['opening'])==4 and all(type(a)==int and 0<=a<49 for a in j['opening']):prior.add(family(j['opening']))
 rng=random.Random(202611298108);jobs=[]
 for geo in ('central','whole'):
  cells=[7*r+c for r in range(1,6) for c in range(1,6)] if geo=='central' else list(range(49))
  for i in range(4):
   while True:
    h=rng.sample(cells,4);f=family(h)
    if f not in prior:break
   prior.add(f);jobs.append(dict(id=len(jobs),opening=h,family=f,geometry=geo,color_order=rng.sample([1,-1],2),order=rng.sample(['A1','C0','MEAN'],3)))
 z=dict(jobs=jobs,source_plan=sha(D/'PLAN81.json'),model=sha(D/'MODEL81.json'),cold=sha(D/'A1_COLD81.json'),anchor=cold['anchor'],iters=96,cache='QUARTZ_DISABLE_NN_CACHE=1',seeds=p['seeds'],models=p['models'],binary=p['binary_sha256'],workers=3,scope='current A1 source reconstruction, 96-request, same-weight common AZ baseline; different native controller paths and effective budget; diagnostic only, historical artifact missing')
 (D/'A1_PLAN81.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('A1 plan',len(jobs),flush=True)
def worker(seed):
 from arena81 import qsearch81,frozen
 from collect81 import inputs,Resident,load_eval,outcome,native58
 import controller_sweep as cs
 import numpy as np,torch
 from quartz.encoders import GomokuEncoder
 native58.T=T;p,m=frozen();z=read(D/'A1_PLAN81.json');assert z['model']==sha(D/'MODEL81.json') and z['source_plan']==sha(D/'PLAN81.json')
 for a in z['models'].values():assert sha(a['path'])==a['sha256']
 cfg,dev=cs.build_base_cfg('gomoku7','cpu',96);a1=next(x for x in cs.build_anchor_candidates(cfg) if x['id']=='A1_legacy_base');assert a1==z['anchor']
 configs={'A1':cs.apply_runtime_overrides(cfg,a1['overrides']),'AZ':cs.apply_runtime_overrides(cfg,dict(search_profile='baseline',vl_mode='disabled',root_only_shaping=True))}
 doc,ref,joint=inputs();ev=load_eval(seed);enc=GomokuEncoder(7,4);clients={};counts={};captures={};total=collections.Counter()
 def hook(tag,x):
  counts[tag]+=int(x[0].shape[0])
  if captures[tag] is None:captures[tag]=x[0][0].detach().cpu().numpy().copy()
 try:
  for tag,c in configs.items():
   cl=cs._new_search_client(z['models'][str(seed)]['path'],dict(c,seed=seed),dev,str(T/'mcts_demo'));clients[tag]=cl;counts[tag]=0;captures[tag]=None
   st=cl.model.state_dict();ss=ev.model.state_dict();assert st.keys()==ss.keys() and all(torch.equal(st[k],ss[k]) for k in st)
   cl.model.register_forward_pre_hook(lambda _m,x,tag=tag:hook(tag,x))
  def original(h,tag,rngseed):
   cl=clients[tag];cl.cfg['seed']=rngseed;side=1-2*(len(h)%2);board=np.zeros(49,dtype=np.int8)
   for i,a in enumerate(h):board[a]=1-2*(i%2)
   n=counts[tag];captures[tag]=None;t=time.perf_counter_ns();z0=cl.search_move(board,side,configs[tag]['penalty_mode']);wall=time.perf_counter_ns()-t
   assert z0 and not z0.get('error');r=z0['realized_budget'];man=z0['search_manifest'];nn=counts[tag]-n
   assert man['benchmark_safe'] and man['requested_iteration_limit']==96 and nn==r['evaluator_calls'],(tag,nn,r,man)
   if nn:
    expected=enc.encode(board,side)
    # Rust board-only from_board_12 has no recent moves: all eight history pairs are t=0.
    expected[:16]=np.tile(expected[:2],(8,1,1))
    assert captures[tag] is not None and np.array_equal(captures[tag],expected),('original repeated-history root feature mismatch',tag,h)
    assert not np.array_equal(captures[tag],enc.encode(board,side)),('unexpected equality to resident encoder',tag,h)
   assert z0['best_move'] not in h
   return dict(move=int(z0['best_move']),nn=nn,wall_ns=wall,manifest=man,budget=r,controller=z0.get('controller_summary'),stop=z0.get('stop_reason'),root_encoding_verified=bool(nn),root_encoding='rust_board_only_repeated_history')
  with Resident(ev,bin=T/'mcts_demo') as s,gzip.open(T/f'A1_ORIGINAL_{seed}.jsonl.gz','wt',compresslevel=3) as ff:
   for j in z['jobs']:
    for color in j['color_order']:
     ep={}
     for arm in ('A1',):
      h=j['opening'].copy();rr=[]
      while outcome(h) is None:
       side=1-2*(len(h)%2);q=side==color;key=arm if q else 'AZ';rs=(202611298108+seed*100000+j['id']*100+len(h))%(2**63)
       if key in clients:r=original(h,key,rs)
       else:
        z0,c,move,gate=qsearch81(s,h,p['arms'],key,doc,ref,joint,m);r=dict(move=move,nn=z0['actual_nn'],wall_ns=z0['wall_ns'],native_kind=z0['kind'],decision=c,gate=gate)
       r.update(role='Q' if q else 'B',player=side,engine=key);rr.append(r);h.append(r['move'])
      w=outcome(h);g=dict(job=j,seed=seed,color=color,arm=arm,history=h,winner=w,score2=1+color*w,rows=rr,nn=sum(r['nn'] for r in rr))
      ep[arm]=g;total['games']+=1;total['moves']+=len(rr);total['physical']+=g['nn']
     ff.write(json.dumps(ep,separators=(',',':'),allow_nan=False)+'\n');total['episodes']+=1
  assert counts['A1']+counts['AZ']+ev.rows==total['physical']
 finally:
  for cl in clients.values():cl.stop()
 path=T/f'A1_ORIGINAL_{seed}.jsonl.gz';print('A1',seed,dict(total),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(total))
def run():
 p=read(D/'A1_PLAN81.json');assert sha(T/'mcts_demo')==p['binary']
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,p['seeds']))
 ct=collections.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['games']==len(p['jobs'])*len(p['seeds'])*2
 (T/'A1_ORIGINAL_LOCK81.json').write_text(json.dumps(dict(files=fs,counts=dict(ct),plan=sha(D/'A1_PLAN81.json'),source=sha(D/'a1_original81.py')),indent=2,sort_keys=True)+'\n');print('A1 arena',dict(ct),flush=True)
if __name__=='__main__':plan() if sys.argv[1]=='plan' else run()
