"""Matched GPU parity with legal-action and trajectory coverage checks."""
import gzip, json, os, sys, tempfile, time
from pathlib import Path
from contextlib import ExitStack
import torch
sys.path.insert(0,str(Path.cwd()))
from tools.quartz174 import parity as p
from tools.release.gpu_ab_v12 import exchange
from tools.release.v12_evidence import compare, configured, require

ref,candidate,checkpoint,observers,dest=map(Path,sys.argv[1:])
bins=dict(ref=ref,cand=candidate)
hashes={k:p.digest(v) for k,v in bins.items()}
net,sha,key=p.load_checkpoint_file(checkpoint)
require(sha==p.digest(checkpoint),"wrong checkpoint")
env=dict(Q170_CACHE_FAST="1",QUARTZ174_REQUIRE_EVALUATOR="1",QUARTZ173_PROD="1")
counts={}
with torch.inference_mode(),ExitStack() as outer,gzip.open(dest/"pairs.jsonl.gz","xt",compresslevel=1) as trace:
    probe=p.PersistentServer174(candidate,env=dict(QUARTZ_V12_RULES_PROBE="1"))
    outer.callback(probe.close)
    for idx,lane in enumerate(p.ALL_LANES):
        obs=observers/f"obs_lofgo_no_{p.FAMILY[lane]}_plastic_ctm.bin"
        obs_sha=p.digest(obs)
        worker=p.make_worker173(net,lane,p.held(lane)[0],batch_tiers=p.DEFAULT_BATCH_TIERS_173)
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            sock=str(Path(tmp)/"eval.sock")
            gpu=p.SocketGpuServer174(worker,sock,key,sha,bin_in=True,bin_out=True,vectorized=True)
            stack.callback(gpu.close)
            ops,_=exchange(probe,dict(cmd="sample_openings",lane=lane,n_pairs=8,seed=1201460+idx))
            openings=ops["openings"][:8]
            require(len(openings)==8,"sample coverage")
            for mode in ("default","warm","cold"):
                with ExitStack() as sessions:
                    servers={}
                    for side,binary in bins.items():
                        server=p.PersistentServer174(binary,env=env)
                        sessions.callback(server.close)
                        servers[side]=server
                        cfg,_=exchange(server,dict(cmd="configure_prod",lane=lane,gpu_spec="bin_io_fast_unix:"+sock,
                            evaluator_path=str(checkpoint),observer_path=str(obs),require_evaluator=True,clear_cache=True))
                        configured(cfg,sha)
                        require(cfg["observer_sha256"]==obs_sha and cfg["weights_digest"]==key,"wrong observer")
                    for oi,op in enumerate(openings):
                        moves=op["moves"].copy()
                        for step in range(8):
                            pair=f"{mode}.{lane}.{oi}.{step}"
                            q=dict(cmd="move",game=p.GAME_NAME_FOR_SERVER[lane],moves=moves,
                                   seed=1201470+idx*100+oi*20+step,controller_mode="quartz_prod" if step%2==0 else "fixed",
                                   virtual_clock_blocks=16,virtual_clock_step_ns=500000,include_visit_probs=True)
                            mask,_=exchange(probe,dict(q,diagnostic_legal_only=True))
                            legal=dict(mask["actions"])
                            order=["ref","cand"] if oi%2==0 else ["cand","ref"]
                            replies={}
                            for side in order:
                                server=servers[side]
                                row=dict(pair=pair,mode=mode,lane=lane,opening=oi,step=step,side=side,order=order,
                                    request=q,observer=obs_sha,binary=hashes[side],checkpoint=sha,legal=list(legal.items()),
                                    utc_ns=time.time_ns(),load=os.getloadavg())
                                try:
                                    if mode!="warm":
                                        cfg,_=exchange(server,dict(cmd="configure_prod",clear_cache=True,clear_tt_pool=mode=="cold"))
                                        require(cfg.get("configured") is True and cfg["observer_sha256"]==obs_sha,"reset")
                                    r,dt=exchange(server,q)
                                    replies[side]=r
                                    row.update(response=r,client_rtt_ns=round(dt*1e6))
                                    require(r["observer_sha256"]==obs_sha and r["weights_digest"]==key,"model drift")
                                    require(legal[r["chosen_idx"]]==[r["move"],r["move_str"]],"encoding")
                                except Exception as exc:
                                    row.update(failed=type(exc).__name__)
                                    raise
                                finally:
                                    print(json.dumps(row,allow_nan=False),file=trace)
                            compare([pair],[(pair,replies["ref"])],[(pair,replies["cand"])],sha,{pair:legal})
                            r=replies["ref"]
                            require(r["next_is_terminal"]==replies["cand"]["next_is_terminal"],"termination")
                            counts[f"{mode}.{lane}.{oi}"]=dict(n=step+1,terminal=r["next_is_terminal"])
                            if r["next_is_terminal"]:break
                            moves.append(r["move_str"] if lane=="chess" else r["chosen_idx"])
            print(lane,"complete",flush=True)
require(len(counts)==216 and all(v["terminal"] or v["n"]==8 for v in counts.values()),"coverage")
(dest/"counts.json").write_text(json.dumps(counts,indent=2))
