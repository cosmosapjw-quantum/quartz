"""Power approximation before opening the new P8 series, using the registered half-width rule."""
from pathlib import Path
import math,json,sys,hashlib
from statistics import NormalDist
root=Path(sys.argv[1])
x=json.loads((root/'performance.json').read_text())
if x['target_violations']:raise SystemExit('diagnostic failed')
n=5
projection={}
for k,r in x['precision_only'].items():
    lo,hi=r['interval']
    effect=8-r['observed']
    sd=max(hi-r['observed'],r['observed']-lo)*math.sqrt(5)/1.96
    n=max(n,r['blocks_floor'],math.ceil(((1.96+NormalDist().inv_cdf(.9))*sd/effect)**2))
    projection[k]={'alternative_ms':r['observed'],'sd_est':sd}
for k,v in projection.items():
    v['projected_power']=NormalDist().cdf((8-v['alternative_ms'])*math.sqrt(n)/max(v['sd_est'],1e-10)-1.96)
assert n<=44
lock=dict(n=n,seeds=list(range(2026121556,2026121556+n)),reserve_us=1250,models=[171,174],target='P8 low, worst lane client RTT p95 paired block bootstrap upper 95% endpoint <=8ms separately for both checkpoints',projection=projection,assumptions='Diagnostic block half-width, normal approximation with local sqrt-n scaling, 90% design target. Consecutive load episodes may be dependent. Not a population guarantee.',decision='one look after execution; errors and timeouts count as exceedances; preserve mixed blocks, never substitute high for low',source=hashlib.sha256((root/'performance.json').read_bytes()).hexdigest(),baseline='G_PROD_04 Origin174 serial server + arena170 p95 worst, gt12=0, b0=0 on 171 as specified')
with (root/'sample_lock.json').open('x') as f:json.dump(lock,f,indent=1)
print(lock)
