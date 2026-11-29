"""Source-reconstructed A1 vs SELECT, common generic AZ96 opponent.
Preserve requested/realized budget distinction. No historical P2 claim.
"""
from paths85 import D,T,ROOT,read,sha,family
import os,sys,random,json,gzip,collections,time
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',QUARTZ_NO_COMPILE='1',QUARTZ_DISABLE_NN_CACHE='1',QUARTZ_SEARCH_STALL_TIMEOUT_S='30')
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
def plan():
 p=read(D/'PLAN85.json');prior=set()
 for pat in ('*/PLAN*.json','*/A1_PLAN*.json','*/HISTORY_PLAN*.json'):
  for f in sorted(D.parent.glob(pat)):
   for j in read(f).get('jobs',[]):
    h=j.get('opening',[])
    if len(h)==4 and all(type(a)==int and 0<=a<49 for a in h):prior.add(family(h))
 rng=random.Random(202611298509);jobs=[];n=len(prior)
 for geo in ('central','whole'):
  cells=[7*r+c for r in range(1,6) for c in range(1,6)] if geo=='central' else list(range(49))
  for i in range(2):
   while True:
    h=rng.sample(cells,4);f=family(h)
    if f not in prior:break
   prior.add(f);jobs.append(dict(id=len(jobs),opening=h,family=f,geometry=geo,color_order=rng.sample([1,-1],2),order=rng.sample(['A1','A1_GATE','C0','CHOSEN'],4)))
 z=dict(jobs=jobs,prior_families=n,source_plan=sha(D/'PLAN85.json'),model=sha(D/'MODEL85.json'),binary=read(D/'BINARY85.json')['binary'],models=p['models'],seeds=p['seeds'],iters=96,price=p.get('price',.01),source_anchor=read(D.parent/'quartz_origin81_bayes_20261129'/'A1_COLD81.json')['anchor'],scope='fresh paired diagnostic, A1, A1_GATE (C0 zero-NN certificate screening, else full A1 with screen charged), C0 and CHOSEN separately vs generic AZ96; differing realized budgets; exploratory attribution diagnostic, not historical P2',workers=3)
 (D/'A1_PLAN85.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('A1_PLAN',n,len(jobs),flush=True)
def decode(x,h):
 import numpy as np
 from history_bridge82 import planes,bitboards
 x=np.asarray(x).reshape(17,49);assert np.all((x==0)|(x==1))
 p=1 if x[16,0] else -1;assert np.all(x[16]==int(p==1))
 cur,opp=x[0].astype(bool),x[1].astype(bool);assert not (cur&opp).any()
 a,b=(cur,opp) if p==1 else (opp,cur)
 aa,bb=bitboards(h);A=sum(1<<int(i) for i in np.flatnonzero(a));B=sum(1<<int(i) for i in np.flatnonzero(b))
 assert A&aa==aa and B&bb==bb
 depth=int(cur.sum()+opp.sum())-len(h);assert depth>=0 and p==1-2*((len(h)+depth)%2)
 rank={};root=set(h)
 for i in np.flatnonzero(cur|opp):
  i=int(i);s=0 if cur[i] else 1;k=int(x[s:16:2,i].sum())
  assert 1<=k<=8
  if i in root:assert k==8
  if k<8:assert k not in rank;rank[k]=i
 assert set(rank)==set(range(1,min(depth,7)+1))
 recent=[rank[k] for k in sorted(rank,reverse=True)]
 assert not (root&set(recent))
 assert all(((A if p*(-1)**(len(recent)-j)==1 else B)>>i)&1 for j,i in enumerate(recent))
 assert np.array_equal(x.reshape(17,7,7),planes(A,B,p,recent))
 return depth,A,B,p,recent
def worker(seed):
 import numpy as np,torch
 import controller_sweep as cs
 from arena85 import search,frozen
 from collect85 import inputs,load_eval,outcome
 from bridge85 import TraceResident
 p,m,old,old83=frozen();z=read(D/'A1_PLAN85.json');assert z['model']==sha(D/'MODEL85.json') and z['binary']==sha(T/'mcts_demo')
 cfg,dev=cs.build_base_cfg('gomoku7','cpu',z['iters']);a1=next(x for x in cs.build_anchor_candidates(cfg) if x['id']=='A1_legacy_base');assert a1==z['source_anchor']
 configs={'A1':cs.apply_runtime_overrides(cfg,a1['overrides']),'AZ':cs.apply_runtime_overrides(cfg,dict(search_profile='baseline',vl_mode='disabled',root_only_shaping=True))}
 doc,ref,joint=inputs();ev=load_eval(seed);clients={};counts=collections.Counter();depths=collections.Counter();active={};validate=False;valid=collections.Counter();maxerr=[0.,0.,0.];total=collections.Counter()
 def hook(tag,x):
  counts[tag]+=int(x[0].shape[0]);h=active[tag]
  for xx in x[0].detach().cpu().numpy():
   depth,*_=decode(xx,h);depths[tag,depth]+=1;valid[tag]+=1
   if depth==0:total['generic_root_rows']+=1
   else:total['generic_leaf_rows']+=1
 def output_hook(tag,x,y):
  if not validate:return
  # Generic batch FP32 versus resident single-row FP32, same tensors and weights.
  with torch.inference_mode():
   for i,xx in enumerate(x[0]):
    lo,va=ev.model(xx.unsqueeze(0));glo,gva=y[0][i],y[1][i]
    a=float((glo-lo[0]).abs().max());b=float((gva-va[0]).abs().max())
    _,A,B,_,_=decode(xx.detach().cpu().numpy(),active[tag]);legal=[j for j in range(49) if not ((A|B)>>j&1)]
    pp=torch.softmax(glo,dim=0)[legal].double();qq=torch.softmax(lo[0],dim=0)[legal].double();c=float((pp/pp.sum()-qq/qq.sum()).abs().max())
    maxerr[0]=max(maxerr[0],a);maxerr[1]=max(maxerr[1],b);maxerr[2]=max(maxerr[2],c)
    assert a<2e-4 and b<2e-5 and c<2e-5,(seed,tag,a,b,c)
    total['parity_reference_rows']+=1
 def generic(h,tag,rngseed):
  cl=clients[tag];cl.cfg['seed']=rngseed;side=1-2*(len(h)%2);board=np.zeros(49,dtype=np.int8)
  for i,a in enumerate(h):board[a]=1-2*(i%2)
  active[tag]=h.copy();n=counts[tag];r0=total['generic_root_rows'];l0=total['generic_leaf_rows']
  st=time.perf_counter_ns();a=cl.search_move(board,side,configs[tag]['penalty_mode']);wall=time.perf_counter_ns()-st
  assert a and not a.get('error');r=a['realized_budget'];man=a['search_manifest'];nn=counts[tag]-n
  assert man['benchmark_safe'] and man['requested_iteration_limit']==z['iters'] and nn==r['evaluator_calls']
  assert total['generic_root_rows']-r0+total['generic_leaf_rows']-l0==nn
  assert a['best_move'] not in h
  return dict(move=int(a['best_move']),nn=nn,wall_ns=wall,manifest=man,budget=r,controller=a.get('controller_summary'),stop=a.get('stop_reason'),root_rows=total['generic_root_rows']-r0,leaf_rows=total['generic_leaf_rows']-l0)
 try:
  for tag,c in configs.items():
   cl=cs._new_search_client(z['models'][str(seed)]['path'],dict(c,seed=seed),dev,str(T/'mcts_demo'));clients[tag]=cl
   st=cl.model.state_dict();ss=ev.model.state_dict();assert st.keys()==ss.keys() and all(torch.equal(st[k],ss[k]) for k in st)
   cl.model.register_forward_pre_hook(lambda _m,x,tag=tag:hook(tag,x))
   cl.model.register_forward_hook(lambda _m,x,y,tag=tag:output_hook(tag,x,y))
  pre=[]
  validate=True
  for j in (z['jobs'][0],z['jobs'][-1]):
   for tag in ('A1','AZ'):
    h=j['opening'];r=generic(h,tag,202611298510+seed*100+j['id'])
    pre.append(dict(job=j['id'],history=h,tag=tag,result=r));total['preflight_nn']+=r['nn']
  validate=False
  refrows=ev.rows;assert refrows==total['parity_reference_rows']==total['preflight_nn']
  print('A1_PREFLIGHT',seed,len(pre),refrows,'maxerr',maxerr,flush=True)
  path=T/f'A1_DIAG_{seed}.jsonl.gz'
  assert not path.exists()
  with TraceResident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as ff:
   for j in z['jobs']:
    for color in j['color_order']:
     ep={}
     for arm in j['order']:
      h=j['opening'].copy();rr=[]
      while outcome(h) is None:
       side=1-2*(len(h)%2);q=side==color;key=arm if q else 'AZ';rs=(202611298509+seed*100000+j['id']*100+len(h))%(2**63)
       if key in clients:r=generic(h,key,rs)
       else:
        z0,move,tag,gate=search(s,h,p['arms'],'C0' if key=='A1_GATE' else key,doc,ref,joint,m,old,old83,seed);c=gate['decision'] if gate else None
        r=dict(move=move,nn=z0['actual_nn'],wall_ns=z0['wall_ns'],native_kind=z0['kind'],cap=z0['cap'],decision=c,gate=gate,cache_receipt=z0['cache_receipt'])
        if key=='A1_GATE':
         probe=dict(r);r['screen_nn']=probe['nn'];r['generic_nn']=0
         if probe['nn']>0:
          r=generic(h,'A1',rs);r.update(screen_nn=probe['nn'],generic_nn=r['nn'],screen=probe);r['nn']+=probe['nn'];r['wall_ns']+=probe['wall_ns']
         else:assert probe['native_kind'] in ('CERTIFICATE','PARTIAL47')
       r.update(role='Q' if q else 'B',player=side,engine=key);rr.append(r);h.append(r['move'])
      w=outcome(h);g=dict(job=j,seed=seed,color=color,arm=arm,history=h,winner=w,score2=1+color*w,rows=rr,nn=sum(r['nn'] for r in rr));ep[arm]=g
      total['games']+=1;total['moves']+=len(rr);total['physical']+=g['nn']
     ff.write(json.dumps(ep,separators=(',',':'),allow_nan=False)+'\n');total['episodes']+=1
  assert counts['A1']+counts['AZ']+ev.rows-refrows-total['preflight_nn']==total['physical']
  assert sum(valid.values())==sum(counts.values())==total['generic_root_rows']+total['generic_leaf_rows']
  total['resident_nn']=ev.rows-refrows
  pf=dict(seed=seed,rows=pre,reference_rows=refrows,max_abs_error=dict(logit=maxerr[0],value=maxerr[1],legal_prior=maxerr[2]),generic_depths={f'{k[0]}:{k[1]}':v for k,v in sorted(depths.items())})
  f=T/f'A1_PREFLIGHT_{seed}.json';f.write_text(json.dumps(pf,indent=2,sort_keys=True)+'\n')
  print('A1_DIAG',seed,dict(total),flush=True);return dict(file=path.name,sha256=sha(path),preflight=f.name,preflight_sha256=sha(f),counts=dict(total))
 finally:
  for cl in clients.values():cl.stop()
def run():
 import multiprocessing as mp
 from concurrent.futures import ProcessPoolExecutor
 p=read(D/'A1_PLAN85.json')
 with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,p['seeds']))
 c=collections.Counter()
 for f in fs:c.update(f['counts'])
 assert c['games']==len(p['jobs'])*len(p['seeds'])*2*4
 (T/'A1_LOCK85.json').write_text(json.dumps(dict(files=fs,counts=dict(c),plan=sha(D/'A1_PLAN85.json'),source=sha(D/'a1_ablation85.py')),indent=2,sort_keys=True)+'\n');print('A1_LOCK',dict(c),flush=True)
if __name__=='__main__':plan() if sys.argv[1]=='plan' else run()
