"""Exercise only the supplied archive's worker, weights, executable and protocol."""
from pathlib import Path
import os,sys,tempfile,contextlib,hashlib,subprocess,json
root=Path.cwd()
binary=root/'bin/mcts_demo'
os.environ.update(QUARTZ174_BIN=str(binary),QUARTZ174_RUN=str(root/'work'),Q173_RUN=str(root/'work'),Q173_RUN171=str(root/'models'))
sys.path.insert(0,str(root/'tree'))
from tools.quartz174 import arena as a
import torch
assert Path(a.__file__).is_relative_to(root/'tree')
ver=sys.argv[1]
cmd=[{'cmd':'version'},{'cmd':'move','game':'tictactoe','moves':[],'iters':16,'seed':7},{'cmd':'quit'}]
out=subprocess.check_output([binary,'--server'],input=''.join(json.dumps(q)+'\n' for q in cmd),text=True)
v,m=map(json.loads,out.splitlines()[:2])
assert v['version']==ver and v['api_version']=='1.1' and m['move'] in range(9)
assert ver in subprocess.check_output([binary,'--version'],text=True)
lane='tictactoe'
probe=dict(lane=lane,planes=[0.]*153,legal=list(range(9)),player=1,n_actions=9,ply=0,game_id=0,visit_probs=[[4,1.]],action_qs=[[4,0.]],terminal_z=0.,value_target=0.,finished=True,plies=9)
obs=root/'observers/obs_lofgo_no_tictactoe_plastic_ctm.bin'
result=dict(version=v,binary=a.digest(binary),cpu=m['move'],gpu=[])
for ckpt in sorted((root/'models').glob('*.pt')):
    with torch.inference_mode(),tempfile.TemporaryDirectory() as td,contextlib.ExitStack() as stack:
        net,h,key=a.load_checkpoint_file(ckpt)
        assert h==a.digest(ckpt)
        worker=a.make_worker173(net,lane,probe,batch_tiers=a.DEFAULT_BATCH_TIERS_173)
        sock=td+'/gpu.sock'
        gpu=a.SocketGpuServer174(worker,sock,key,h,bin_in=True,bin_out=True,vectorized=True)
        stack.callback(gpu.close)
        srv=a.PersistentServer174(binary,env=dict(QUARTZ173_PROD='1',Q170_CACHE_FAST='1',QUARTZ174_REQUIRE_EVALUATOR='1'))
        stack.callback(srv.close)
        cfg,_=srv.send(dict(cmd='configure_prod',lane=lane,gpu_spec='bin_io_fast_unix:'+sock,evaluator_path=str(ckpt),observer_path=str(obs),require_evaluator=True,clear_cache=True))
        assert cfg['observer_sha256']==a.digest(obs) and cfg['weights_digest']==key
        r,_=srv.send(dict(cmd='move',game=lane,moves=[],controller_mode='quartz_prod',budget_us=8000,hard_budget=True,require_evaluator=True,seed=7,include_visit_probs=True))
        assert r['evaluator_loaded'] and r['evaluator_sha256']==h and r['weights_digest']==key
        assert r['observer_sha256']==a.digest(obs) and r['chosen_idx'] in range(9) and r['visit_probs'] and r['sims_total']>0
        result['gpu'].append({k:r[k] for k in ('evaluator_sha256','observer_sha256','chosen_idx','sims_total')})
assert len(result['gpu'])==2
print(json.dumps(result))
