"""Low diagnostic surplus after pre-search. Fit a global static control without game-specific parameters."""
import gzip,json,sys,math,hashlib
from pathlib import Path
import numpy as np
z,dest=map(Path,sys.argv[1:])
values={}
for d in json.loads((z/'analysis/primary/score.json').read_text())['blocks']:
 if not d['key'].endswith('request.low'):continue
 for row in map(json.loads,gzip.open(z/d['path'])):
    if row['i']<0 or row['side']!='cand':continue
    r=row['response']
    pre=8000-r['budget_reserve_us']-r['search_budget_us']
    terminal=row['rtt_ns']/1000-r['wall_ms']*1000-pre
    values.setdefault(d['key']+'.'+row['lane'],[]).append([pre,terminal])
assert len(values)==18 and all(len(v)==500 for v in values.values())
data={k:dict(pre_post_corr=float(np.corrcoef(np.array(v).T)[0,1]),p99_us=float(np.percentile(np.array(v)[:,1],99)),p95_us=float(np.percentile(np.array(v)[:,1],95))) for k,v in values.items()}
reserve=math.ceil(max(v['p99_us'] for v in data.values())/50)*50
out=dict(control_us=600,proposed_us=reserve,by_stratum=data,selection='Round up worst stratum empirical p99 of RTT minus actual search and inferred pre-search to 50 us. Single value across all lanes and checkpoints. Not a bound. No extra terminal margin in the server.',source=hashlib.sha256((z/'performance.json').read_bytes()).hexdigest(),purpose='P8 class B only. Compare on fresh diagnostic input. Never credit lost simulations as implementation improvement.')
(dest/'reserve.json').write_text(json.dumps(out,indent=1))
print(reserve,sorted((v['p99_us'],k) for k,v in data.items())[-3:],np.median([v['pre_post_corr'] for v in data.values()]))
