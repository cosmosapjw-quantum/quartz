"""Reconstruct exact source anchor, not absent historical run manifest."""
from plan81 import D,ROOT,T,read,sha
import sys,os,json,time
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',QUARTZ_NO_COMPILE='1',QUARTZ_SEARCH_STALL_TIMEOUT_S='20')
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import controller_sweep as cs
import numpy as np,torch
from quartz.alphazero_train import rust_search_options
def main():
 torch.set_num_threads(1)
 p=read(D/'PLAN81.json');cfg,dev=cs.build_base_cfg('gomoku7','cpu',96)
 a1=next(x for x in cs.build_anchor_candidates(cfg) if x['id']=='A1_legacy_base')
 a=cs.apply_runtime_overrides(cfg,a1['overrides']);assert a['penalty_mode']=='GatedRefreshLegacy' and not a['root_only_shaping'] and a['prior_refresh_rate']==0
 base=cs.apply_runtime_overrides(cfg,dict(search_profile='baseline',vl_mode='disabled',root_only_shaping=True))
 out=dict(anchor=a1,documented_arena_iters=96,original_historical_report_present=False,source_hashes={str(f.relative_to(ROOT)):sha(f) for f in [ROOT/'scripts/controller_sweep.py',ROOT/'quartz/selfplay_runtime.py',ROOT/'quartz/training_catalog.py',ROOT/'docs/ABLATION_GUIDE.md',ROOT/'docs/RESEARCH_READINESS.md']},binary=sha(T/'mcts_demo'),records=[],scope='current source reconstruction, historical confirmatory report not present at documented path; original P2 not certified')
 for seed in p['seeds']:
  for tag,c in [('A1',a),('AZ',base)]:
   c=dict(c,seed=seed);r=dict(seed=seed,arm=tag,options=rust_search_options(c),iters=c['iters'])
   client=None
   try:
    client=cs._new_search_client(p['models'][str(seed)]['path'],c,dev,str(T/'mcts_demo'))
    n=[0];hook=client.model.register_forward_pre_hook(lambda model,x:n.__setitem__(0,n[0]+int(x[0].shape[0])))
    h=[0,8,25,40];board=np.zeros(49,dtype=np.int8)
    for i,m in enumerate(h):board[m]=1-2*(i%2)
    t=time.perf_counter_ns();z=client.search_move(board,1,c['penalty_mode']);wall=time.perf_counter_ns()-t
    assert isinstance(z,dict) and not z.get('error') and z['best_move'] not in h
    r.update(status='EXECUTED',physical_nn=n[0],wall_ns=wall,result=z,manifest=z.get('search_manifest'))
    hook.remove()
   except Exception as e:r.update(status='BLOCKED',error=repr(e))
   finally:
    if client:client.stop()
   out['records'].append(r);print(tag,seed,r['status'],'physical',r.get('physical_nn'),'manifest',r.get('manifest'),'error',r.get('error'),flush=True)
 (D/'A1_PREFLIGHT81.json').write_text(json.dumps(out,indent=2,sort_keys=True,default=str)+'\n')
 print('A1 preflight executed',sum(r['status']=='EXECUTED' for r in out['records']),'of',len(out['records']),flush=True)
if __name__=='__main__':main()
