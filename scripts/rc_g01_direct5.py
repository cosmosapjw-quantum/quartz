"""Direct O5. Run one complete lane on matched, live Gen2 evaluators."""
from c05_schedule import openings as schedule
import json,sys,time,os,tempfile,gzip,hashlib,signal
from contextlib import ExitStack
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
from tools.quartz174 import arena as a
from tools.release.v12_evidence import require,configured
out=Path(os.environ['QUARTZ_TRIAL'])
ref,cand,ckpt,obsdir=map(Path,sys.argv[1:5])
lane=sys.argv[5]
n=int(sys.argv[6])
idx=a.ALL_LANES.index(lane)
diag=n!=192
assert n in (2,14,192)
seed=(2026121541 if diag else 2026121600)+idx
move_seed=(2026121541 if diag else 2026121614)+idx
obs=obsdir/f"obs_lofgo_no_{a.FAMILY[lane]}_plastic_ctm.bin"
osh=a.digest(obs)
net,sha,key=a.load_checkpoint_file(ckpt)
assert sha==a.digest(ckpt)=='a49e83e230a6ebec3e85d2c171d752e7c7a3494ef24243d0ffafdd2a1c42c7ca'
assert a.digest(ref)=='e02c77368e3260c054d512059ca977eff39a137b48fe51d11246dd5a2ee6d819'
assert a.digest(cand)=='d39ed07be322b1e9259f9124e55086f6769605db40041ced6024ea705325f42e'
def expired(*_):raise TimeoutError('reply over 30s')
signal.signal(signal.SIGALRM,expired)
class Trace(a.PersistentServer174):
    def send(self,q):
        if n==14 and q["cmd"]=="move":q=dict(q,budget_scope="request",budget_reserve_us=1250 if self.side=="S" else 600)
        row=dict(at=time.time_ns(),side=self.side,pair=pair,request=q,load=os.getloadavg())
        signal.alarm(30)
        try:
            r,dt=super().send(q)
            row.update(response=r,rtt_ns=round(dt*1e6))
            if q['cmd']=='move':
                assert 'error' not in r and r['clock']=='wall' and r['budget_scope']==('request' if n==14 else 'search')
                assert r['observer_sha256']==osh and r['evaluator_sha256']==sha and r['weights_digest']==key
                assert r['controller_mode']=='quartz_prod' and r['budget_us']==8000
            if q['cmd']=='configure_prod' and 'lane' in q:configured(r,sha)
            if q['cmd']=='configure_prod' and 'lane' not in q:assert r['configured'] is True and r['observer_sha256']==osh
            return r,dt
        except Exception as exc:
            row['failure']=type(exc).__name__
            if isinstance(exc,TimeoutError):self.proc.kill()
            raise
        finally:
            signal.alarm(0)
            print(json.dumps(row,allow_nan=False),file=raw)
pair=-1
with torch.inference_mode(),tempfile.TemporaryDirectory() as td,ExitStack() as stack,gzip.open(out/'moves.jsonl.gz','xt',compresslevel=1) as raw,(out/'pairs.jsonl').open('x',buffering=1) as f:
    worker=a.make_worker173(net,lane,a.held(lane)[0],batch_tiers=a.DEFAULT_BATCH_TIERS_173)
    sock=td+'/gpu.sock'
    gpu=a.SocketGpuServer174(worker,sock,key,sha,bin_in=True,bin_out=True,vectorized=True)
    stack.callback(gpu.close)
    servers=[]
    openings=None
    for side,binary in [('S',cand),('off' if n==14 else 'v110',cand if n==14 else ref)]:
        srv=Trace(binary,env=dict(QUARTZ173_PROD='1',Q170_CACHE_FAST='1',QUARTZ174_REQUIRE_EVALUATOR='1'))
        stack.callback(srv.close)
        srv.side=side
        servers.append(srv)
        cfg,_=srv.send(dict(cmd='configure_prod',lane=lane,gpu_spec='bin_io_fast_unix:'+sock,evaluator_path=str(ckpt),observer_path=str(obs),require_evaluator=True,clear_cache=True))
        assert cfg['observer_sha256']==osh and cfg['weights_digest']==key
        result=dict(openings=schedule(lane,seed,'exploration' if diag else 'confirmation',n))
        if openings is None:openings=result['openings']
        else:assert result['openings']==openings
    assert len(openings)==n
    (out/'manifest.json').write_text(json.dumps(dict(lane=lane,n=n,seed=seed,move_seed=move_seed,observer=osh,model=sha,S=a.digest(cand),opponent=a.digest(cand if n==14 else ref),reserve_ab=n==14,openings=openings)))
    for pair,op in enumerate(openings):
        result=a.play_confirmatory_pair_on_server(*servers,lane=lane,server_game=a.GAME_NAME_FOR_SERVER[lane],pair_id=pair,opening=op,ctrl_a='quartz_prod',ctrl_b='quartz_prod',expected_eval_sha=sha,expected_obs_sha_a=osh,expected_obs_sha_b=osh,seed=move_seed)
        assert len(result['games'])==2
        print(json.dumps(result,allow_nan=False),file=f)
        raw.flush()
        if pair%16==15:print(lane,pair+1,flush=True)
