"""Exploratory diagnostic only. Same model and openings for all arms."""
import hashlib, json, os, sys, tempfile, time, random
from pathlib import Path
from contextlib import ExitStack
import numpy as np
import torch

sys.path.insert(0,str(Path.cwd()))
from tools.quartz174 import parity as p
from tools.release.gpu_ab_v12 import exchange
from tools.release.v12_evidence import require, configured, validate, compare

binary, old, checkpoint, observers, m01, out = map(Path, sys.argv[1:])
sha_bin = p.digest(binary)
train=np.load(m01/'raw/cost.npz')
x=train["block_us"][train["partition"]=="train"]
scale=float(np.quantile(x[:,1:]/x[:,:1],.999,method="higher"))
fit=json.load(open(m01/"fit.json"))["scale"]
arms=dict(previous=None,off=None,tail=scale,residual=fit,forced=1e12,invalid="NaN")
net,sha,key=p.load_checkpoint_file(checkpoint)
require(sha==p.digest(checkpoint),"checkpoint")
randomizer=random.Random(2026121890)
with out.open('x',buffering=1) as stream, torch.inference_mode(), ExitStack() as outer:
    probe=p.PersistentServer174(old,env=dict(QUARTZ_V12_RULES_PROBE="1"))
    outer.callback(probe.close)
    old_sha=p.digest(old)
    for idx,lane in enumerate(p.ALL_LANES):
        obs=observers/f"obs_lofgo_no_{p.FAMILY[lane]}_plastic_ctm.bin"
        obs_sha=p.digest(obs)
        worker=p.make_worker173(net,lane,p.held(lane)[0],batch_tiers=p.DEFAULT_BATCH_TIERS_173)
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            sock=str(Path(tmp)/"eval.sock")
            gpu=p.SocketGpuServer174(worker,sock,key,sha,bin_in=True,bin_out=True,vectorized=True)
            stack.callback(gpu.close)
            servers={}
            for name,v in arms.items():
                env=dict(QUARTZ173_PROD="1",QUARTZ174_REQUIRE_EVALUATOR="1",Q170_CACHE_FAST="1")
                if v is not None:env["QUARTZ_V12_DIAGNOSTIC_SCALE"]=str(v)
                server=p.PersistentServer174(old if name=="previous" else binary,env=env)
                stack.callback(server.close)
                cfg,_=exchange(server,dict(cmd="configure_prod",lane=lane,gpu_spec="bin_io_fast_unix:"+sock,
                    evaluator_path=str(checkpoint),observer_path=str(obs),require_evaluator=True,clear_cache=True))
                configured(cfg,sha)
                require(cfg["observer_sha256"]==obs_sha and cfg["weights_digest"]==key,"config mismatch")
                servers[name]=server
            ops,_=exchange(servers["off"],dict(cmd="sample_openings",lane=lane,n_pairs=2,seed=2026121890+idx))
            require(len(ops["openings"])>=2,"openings")
            for oi,op in enumerate(ops["openings"][:2]):
                q=dict(cmd="move",game=p.GAME_NAME_FOR_SERVER[lane],moves=op["moves"],
                       seed=2026121860+idx,controller_mode="quartz_prod")
                mask,_=exchange(probe,dict(q,diagnostic_legal_only=True))
                legal=dict(mask["actions"])
                for mode in ["warmup","virtual","search","request"]:
                    request=dict(q,virtual_clock_blocks=16,virtual_clock_step_ns=500000,include_visit_probs=True) if mode=="virtual" else dict(q,hard_budget=True,budget_us=8000,budget_scope="search" if mode=="warmup" else mode)
                    order=list(arms)
                    randomizer.shuffle(order)
                    replies={}
                    for name in order:
                        s=servers[name]
                        cfg,_=exchange(s,dict(cmd="configure_prod",clear_cache=True))
                        require(cfg.get("configured") is True and cfg["observer_sha256"]==obs_sha,"reset")
                        row=dict(lane=lane,opening=oi,mode=mode,arm=name,scale=arms[name],request=request,
                            binary=old_sha if name=="previous" else sha_bin,checkpoint=sha,observer=obs_sha,
                            order=order,load=os.getloadavg(),utc_ns=time.time_ns(),legal=list(legal.items()))
                        try:
                            r,dt=exchange(s,request)
                            row.update(response=r,client_rtt_ns=round(dt*1e6))
                            validate(r,sha,legal,"virtual" if mode=="virtual" else "wall",request.get("budget_scope","search"))
                            require(legal[r["chosen_idx"]]==[r["move"],r["move_str"]] and r["weights_digest"]==key
                                    and r["observer_sha256"]==obs_sha,"move/model")
                            replies[name]=r
                        except Exception as exc:
                            row.update(failed=type(exc).__name__,exceeded=True)
                            raise
                        finally:
                            print(json.dumps(row,allow_nan=False),file=stream)
                    if mode=="virtual":
                        for name in arms:
                            compare([0],[(0,replies["previous"])],[(0,replies[name])],sha,{0:legal})
        print(lane,flush=True)
