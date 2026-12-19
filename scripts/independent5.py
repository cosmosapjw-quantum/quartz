"""One serialized diagnostic session with independent per-block streams and blinded load classification."""
import sys,time,os,subprocess,json,gzip,tempfile,random,threading,hashlib
from contextlib import ExitStack
from pathlib import Path
import torch
sys.path.insert(0,str(Path.cwd()))
from tools.quartz174 import parity as p
from c05_schedule import openings
from tools.release.gpu_ab_v12 import exchange
from tools.release.v12_evidence import require,configured,validate
out=Path(os.environ['QUARTZ_TRIAL'])
ref,cand,checkpoint,obsdir=map(Path,sys.argv[1:5])
seeds=list(map(int,sys.argv[5:]))
assert len(set(seeds))==len(seeds) and all(s in [2026121556, 2026121557, 2026121558, 2026121559, 2026121560, 2026121561, 2026121562] and s not in range(2026121530,2026121534) for s in seeds)
bins=dict(ref=ref,cand=cand)
hashes={k:p.digest(v) for k,v in bins.items()}
net,sha,key=p.load_checkpoint_file(checkpoint)
require(sha==p.digest(checkpoint),"checkpoint")
env=dict(QUARTZ173_PROD="1",QUARTZ174_REQUIRE_EVALUATOR="1",Q170_CACHE_FAST="1")
def sample():
    return dict(time=time.time_ns(),load=os.getloadavg(),affinity=sorted(os.sched_getaffinity(0)),
         gpu=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip(),
         clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).strip())
def monitor():
    with (out/'host.jsonl').open('x',buffering=1) as f:
        while not finish.is_set():
            now=time.monotonic()
            print(json.dumps(sample()),file=f)
            finish.wait(max(0,5-(time.monotonic()-now)))
finish=threading.Event()
thread=threading.Thread(target=monitor,daemon=True)
thread.start()
with ExitStack() as stack,torch.inference_mode(),tempfile.TemporaryDirectory() as tmp:
    stack.callback(thread.join,6)
    stack.callback(finish.set)
    probe=p.PersistentServer174(cand,env=dict(QUARTZ_V12_RULES_PROBE='1'))
    stack.callback(probe.close)
    resources={}
    for idx,lane in enumerate(p.ALL_LANES):
        obs=obsdir/f"obs_lofgo_no_{p.FAMILY[lane]}_plastic_ctm.bin"
        worker=p.make_worker173(net,lane,p.held(lane)[0],batch_tiers=p.DEFAULT_BATCH_TIERS_173)
        sock=f'{tmp}/{idx}.sock'
        gpu=p.SocketGpuServer174(worker,sock,key,sha,bin_in=True,bin_out=True,vectorized=True)
        stack.callback(gpu.close)
        resources[lane]=(obs,p.digest(obs),sock)
    for seed in seeds:
        if (obsdir.parents[1]/'tmp/quiet_gate.lock').exists():raise RuntimeError('quiet watcher')
        scopes=['request']
        rng=random.Random(seed)
        rng.shuffle(scopes)
        for scope in scopes:
            lanes=list(p.ALL_LANES)
            rng.shuffle(lanes)
            tag=f'{seed}-{scope}'
            start=sample()
            print(tag,'start',start['load'],start['gpu'],flush=True)
            with gzip.open(out/(tag+'.jsonl.gz'),'xt',compresslevel=1) as f:
                for lane in lanes:
                    obs,digest,sock=resources[lane]
                    ops=dict(openings=openings(lane,seed,'confirmation',100))
                    assert len(ops['openings'])>=100
                    with ExitStack() as sessions:
                        servers={}
                        for side,path in bins.items():
                            s=p.PersistentServer174(path,env=env)
                            sessions.callback(s.close)
                            servers[side]=s
                            cfg,_=exchange(s,dict(cmd='configure_prod',lane=lane,gpu_spec='bin_io_fast_unix:'+sock,evaluator_path=str(checkpoint),observer_path=str(obs),require_evaluator=True,clear_cache=True))
                            configured(cfg,sha)
                            require(cfg['observer_sha256']==digest and cfg['weights_digest']==key,'configuration')
                        flips=[0,1]*25
                        rng.shuffle(flips)
                        for i in range(-2,100):
                            op=ops['openings'][max(i,0)]
                            order=['ref','cand']
                            if (i%2)^flips[i//2]:order.reverse()
                            def request():
                                data=dict(cmd='move',game=p.GAME_NAME_FOR_SERVER[lane],moves=op['moves'],seed=seed,controller_mode='quartz_prod' if i%2==0 else 'fixed',budget_scope=scope,budget_us=8000,hard_budget=True)
                                if scope=='request':data.update(budget_reserve_us=1250)
                                return data
                            mask,_=exchange(probe,dict(request(),diagnostic_legal_only=True))
                            legal=dict(mask['actions'])
                            for side in order:
                                s=servers[side]
                                cfg,_=exchange(s,dict(cmd='configure_prod',clear_cache=True))
                                require(cfg.get('configured') is True and cfg['observer_sha256']==digest,'reset')
                                row=dict(side=side,binary=hashes[side],checkpoint=sha,observer=digest,lane=lane,scope=scope,seed=seed,i=i,opening=op,order=order,load=os.getloadavg(),utc_ns=time.time_ns())
                                try:
                                    begin=time.perf_counter_ns()
                                    query=request()
                                    r,ms=exchange(s,query)
                                    elapsed=time.perf_counter_ns()-begin
                                    row.update(request=query,response=r,rtt_ns=round(ms*1e6),e2e_ns=elapsed)
                                    validate(r,sha,legal,'wall',scope)
                                    require('visit_probs' not in r and legal[r['chosen_idx']]==[r['move'],r['move_str']] and r['observer_sha256']==digest and r['weights_digest']==key,'identity')
                                except Exception as exc:
                                    row.update(failure=type(exc).__name__,request=request())
                                    raise
                                finally:
                                    print(json.dumps(row,allow_nan=False),file=f)
            end=sample()
            (out/(tag+'.json')).write_text(json.dumps(dict(start=start,end=end,lanes=lanes,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())))
            print(tag,'complete',end['load'],flush=True)
