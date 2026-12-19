"""Paired same-start, same-seed games through the frozen production server, including sparse targets."""
from g02_positions import Planes,t
import sys,os,json,gzip,tempfile,time,math,signal
from contextlib import ExitStack
from pathlib import Path
import torch
from tools.quartz174 import arena as a, split as sp
from tools.release.v12_evidence import configured,validate
dest=Path(os.environ['QUARTZ_TRIAL'])
encoder,guide,bankfile=map(Path,sys.argv[1:4])
panel=int(sys.argv[4])
book=json.loads(bankfile.read_text())
assert a.digest(a.BIN)=='7aa1b611e1bc5712513133ffbabad318a9c843a09c0935d2497df3c9ba1a6d12'
net,sha,key=a.load_checkpoint_file(guide)
assert sha==a.digest(guide)
if panel<=4:assert sha=='724cf08dcf13ce46f82d36a75081f225ddf9faf59beb7895fc00eb444418e1a8'
def timeout(*_):raise TimeoutError('server timeout')
signal.signal(signal.SIGALRM,timeout)
obsdir=Path.cwd().parent/'quartz_v110_release_20261215_run/assets/observers'
meta=dict(panel=panel,guide=sha,encoder=a.digest(encoder),binary=a.digest(a.BIN),bank=a.digest(bankfile),games=[])
with torch.inference_mode(),gzip.open(dest/'calls.jsonl.gz','xt',compresslevel=1) as raw, gzip.open(dest/'data.jsonl.gz','xt',compresslevel=1) as data, ExitStack() as outer:
    pos=Planes(encoder)
    outer.callback(pos.close)
    for li,lane in enumerate(a.ALL_LANES):
        obs=obsdir/f'obs_lofgo_no_{a.FAMILY[lane]}_plastic_ctm.bin'
        with ExitStack() as stack:
            worker=a.make_worker173(net,lane,a.held(lane)[0],batch_tiers=a.DEFAULT_BATCH_TIERS_173)
            sock=stack.enter_context(tempfile.TemporaryDirectory())+'/gpu.sock'
            gpu=a.SocketGpuServer174(worker,sock,key,sha,bin_in=True,bin_out=True,vectorized=True)
            stack.callback(gpu.close)
            for arm in (['quartz'] if panel>=5 else (['fixed','quartz'] if (panel+li)%2==0 else ['quartz','fixed'])):
                ctrl='quartz_prod' if arm=='quartz' else 'fixed'
                srv=a.PersistentServer174(a.BIN,env=dict(QUARTZ173_PROD='1',Q170_CACHE_FAST='1',QUARTZ174_REQUIRE_EVALUATOR='1'))
                stack.callback(srv.close)
                tag=f'{panel}-{arm}-{lane}'
                def send(q):
                    rec=dict(tag=tag,game=gid,request=q,time=time.time_ns())
                    signal.alarm(30)
                    try:
                        b,dt=srv.send(q)
                        rec.update(response=b,rtt_ns=round(dt*1e6))
                        return b
                    except Exception as e:
                        rec['failure']=type(e).__name__
                        if isinstance(e,TimeoutError):srv.proc.kill()
                        raise
                    finally:
                        signal.alarm(0)
                        print(json.dumps(rec,allow_nan=False),file=raw)
                gid=-1
                cfg=send(dict(cmd='configure_prod',lane=lane,gpu_spec='bin_io_fast_unix:'+sock,evaluator_path=str(guide),observer_path=str(obs) if arm=='quartz' else 'stat',require_evaluator=True,clear_cache=True))
                configured(cfg,sha)
                if arm=='quartz':assert cfg['observer_sha256']==a.digest(obs)
                ops=book[lane]['eval'][0:8] if panel==0 else book[lane]['eval'][8:] if panel==6 else book[lane]['train'][(panel-1)*16:panel*16]
                for gid,op in enumerate(ops):
                    started=time.monotonic_ns()
                    assert send(dict(cmd='configure_prod',clear_cache=True))['configured']
                    indices=op['indices'].copy()
                    moves=op['moves'].copy()
                    state=pos.read(lane,indices)
                    assert list(sp.symmetry_orbit_key_v174(lane,state))==op['orbit']
                    hist=[]
                    while not state['finished'] and len(moves)<a.PRIMARY_MAX_PLIES[lane]+a.CONTINUATION_EXTRA_PLIES.get(lane,0):
                        ply=len(moves)
                        seed=2026121701+panel*9+li
                        b=send(dict(cmd='move',game=lane,moves=moves,controller_mode=ctrl,budget_us=3000,hard_budget=True,include_visit_probs=True,require_evaluator=True,seed=seed))
                        legal=state['legal']
                        validate(b,sha,legal,'wall')
                        assert b['weights_digest']==key and b['observer_sha256']==cfg['observer_sha256'] and b['controller_mode']==('fixed_v5eb' if ctrl=='fixed' else ctrl)
                        v=b['visit_probs']
                        assert 0<len(v)==len(dict(v)) and all(i in legal and 0<=p<=1 for i,p in v) and abs(math.fsum(p for i,p in v)-1)<1e-6
                        hist.append(dict(state,game_id=gid,ply=ply,visit_probs=v,opening=op['opening'],_source_tag=tag))
                        indices.append(b['chosen_idx'])
                        moves.append(b['move_str'] if lane=='chess' else b['chosen_idx'])
                        state=pos.read(lane,indices)
                        assert b['next_is_terminal']==state['finished'] and b['next_player']==state['player']
                        if state['finished']:assert state['outcome_p1']==b['next_outcome_p1']
                    assert hist
                    for r in hist:
                        z=state['outcome_p1']*r['player']
                        r.update(terminal_z=z,z=z,finished=state['finished'],plies=len(moves))
                        print(json.dumps(r,allow_nan=False),file=data)
                    meta['games'].append(dict(tag=tag,gid=gid,elapsed_ns=time.monotonic_ns()-started,opening=op['opening'],moves=moves,finished=state['finished'],outcome=state['outcome_p1'],count=len(hist)))
                print(tag,len(ops),flush=True)
meta['peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
(dest/'games.json').write_text(json.dumps(meta,allow_nan=False))
