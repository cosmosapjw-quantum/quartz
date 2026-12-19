"""Controlled co-tenancy. Only one-thread QUARTZ CPU servers at SCHED_IDLE. No latency measurement in load generators."""
import sys,os,json,time,subprocess,hashlib,concurrent.futures,threading
from pathlib import Path
binary,source,dest=map(Path,sys.argv[1:])
env=dict(os.environ,OMP_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
text=source.read_text()
assert len(text.splitlines())==288
end=threading.Event()
deadline=time.monotonic()+540
def replay(k):
    cycles=0
    first=None
    start=time.time_ns()
    while not end.is_set() and time.monotonic()<deadline:
        r=subprocess.run(['chrt','--idle','0',binary,'--server'],input=text,env=env,text=True,capture_output=True,timeout=90,check=True)
        answers=list(map(json.loads,r.stdout.splitlines()))
        assert len(answers)==288
        records=[[a[x] for x in ('move','sims_total','root_value','visit_probs','blocks')] for a in answers if 'move' in a]
        assert len(records)==144
        digest=hashlib.sha256(json.dumps(records).encode()).hexdigest()
        if not first:first=digest
        assert digest==first
        cycles+=1
    return dict(start=start,end=time.time_ns(),cycles=cycles,digest=first)
def log(event):
    print(json.dumps(dict(time=time.time_ns(),load=os.getloadavg(),event=event)),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=14) as pool:
    jobs=[]
    try:
        while not (dest/'stop').exists() and time.monotonic()<deadline:
            load=os.getloadavg()[0]
            if load>30:raise RuntimeError('stop to yield to other work')
            if not jobs or (load<17.5 and time.monotonic()-last>35):
                n=min(14-len(jobs),max(1,round(19-load)))
                last=time.monotonic()
                jobs.extend(pool.submit(replay,i) for i in range(n))
            for j in jobs:
                if j.done():j.result()
            log(dict(threads=len(jobs)))
            if load>16.7 and not (dest/'ready').exists():(dest/'ready').touch()
            time.sleep(5)
    finally:
        end.set()
        for job in jobs:log(job.result())
