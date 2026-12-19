"""Invoke the frozen Origin174 timing paths. Capture raw replies after the client timer, not in the timing interval."""
from pathlib import Path
import os,sys,gzip,json,subprocess,time,threading
sys.path.insert(0,str(Path.cwd()))
import torch
from tools.quartz174 import parity as p
out=Path(os.environ['QUARTZ_TRIAL'])
ckpt=Path(sys.argv[1])
net,sha,key=p.load_checkpoint_file(ckpt)
assert sha==p.digest(ckpt)=='724cf08dcf13ce46f82d36a75081f225ddf9faf59beb7895fc00eb444418e1a8'
assert p.digest(p.BIN)=='d39ed07be322b1e9259f9124e55086f6769605db40041ced6024ea705325f42e'
servers=[]
games=[]
samples=[]
done=threading.Event()
def watch():
    while not done.is_set():
        samples.append([time.time_ns(),os.getloadavg(),subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)])
        done.wait(4.9)
class LogServer(p.PersistentServer174):
    def send(self,obj):
        before=time.time_ns()
        try:r,dt=super().send(obj)
        except Exception as e:
            servers.append(dict(time=before,error=type(e).__name__,request=obj))
            raise
        servers.append(dict(time=before,load=os.getloadavg(),request={**obj,'moves':list(obj['moves'])} if 'moves' in obj else obj,response=r,rtt_ms=dt))
        return r,dt
def capture(cmd,*args,**kw):
    if isinstance(cmd,list) and 'arena170' in cmd:
        at=time.time_ns()
        raw=original(cmd,*args,**kw)
        games.append(dict(time=at,command=cmd,reply=json.loads(raw),load=os.getloadavg()))
        return raw
    return original(cmd,*args,**kw)
original=subprocess.check_output
p.PersistentServer174=LogServer
subprocess.check_output=capture
t=threading.Thread(target=watch)
t.start()
try:
    torch.cuda.reset_peak_memory_stats()
    srv=p.run_serial_gpu_8ms_server_bench(net,sha,key)
    (out/'server.json').write_text(json.dumps(srv,indent=1))
    arena=p.run_hard8_gate(net,sha,key)
    (out/'arena.json').write_text(json.dumps(arena,indent=1))
finally:
    done.set()
    t.join()
    subprocess.check_output=original
    for name,rows in [('requests',servers),('games',games),('host',samples)]:
        with gzip.open(out/(name+'.jsonl.gz'),'xt') as f:
            for row in rows:print(json.dumps(row,allow_nan=False),file=f)
assert len(games)==9 and len(srv['lanes'])==9
assert samples and all(r[1][0]<=16 for r in samples)
g=dict(binary=p.digest(p.BIN),model=sha,search_p95_us=max(srv['max_lane_search_p95_ms']*1000,arena['hard_budget_8ms_all_9_lanes_p95_us_max']),gt12=arena['hard_budget_8ms_queries_gt_12ms_count']+srv['search_gt12_count'],block0=arena['hard_budget_8ms_block0_overruns']+srv['search_block0_overruns'],reserved_mib=max(srv['peak_vram_reserved_MiB'],arena['peak_vram_reserved_MiB']),games=sum(l['games'] for l in arena['lanes'].values()),arena_moves=arena['total_moves'])
g['pass']=g['search_p95_us']<=8000 and g['gt12']==g['block0']==0 and g['reserved_mib']<=4096
(out/'gate.json').write_text(json.dumps(g,indent=1))
print(g)
