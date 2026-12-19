"""Keep both complete CPU streams; parity.py unsets production env, so set it in the child."""
import sys, os, gzip, time, json, math, subprocess
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from tools.release import decision_parity as p
out=Path(sys.argv[1])
prod=out.stem=="prod"
class Capture(p.Server):
    def __init__(self,path):
        self.path=path
        env=dict(os.environ,RAYON_NUM_THREADS="1",OMP_NUM_THREADS="1")
        for k in ("QUARTZ174_REQUIRE_EVALUATOR","QUARTZ173_PROD","QUARTZ174_PROD"):env.pop(k,None)
        if prod: env["QUARTZ173_PROD"]="1"
        self.p=subprocess.Popen([path,"--server"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,env=env)
    def send(self,q):
        start=time.monotonic_ns()
        r=super().send(q)
        print(json.dumps([self.path,q,r,time.monotonic_ns()-start],allow_nan=False),file=trace)
        if q["cmd"]=="move" and not r.get("error_code"):
            v=r["visit_probs"]
            assert len(v)>0 and len(dict(v))==len(v) and all(math.isfinite(x) and x>=0 for _,x in v) and abs(math.fsum(x for _,x in v)-1)<1e-5
            assert all(r[k] is not None for k in p.KEYS if k!="error_code")
        return r
p.Server=Capture
with gzip.open(out.with_suffix(".jsonl.gz"),"xt",compresslevel=1) as trace:
    p.main()
r=json.loads(out.read_text())
assert r["summary"]["requests_per_binary"]==1279 and not r["summary"]["mismatches"]
assert all(l["openings_identical"] for l in r["lanes"].values())
