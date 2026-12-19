"""Explain observed violations without assuming asynchronous intervals add."""
from pathlib import Path
import sys,json,gzip,collections
import numpy as np
src=Path(sys.argv[1])
scores=json.loads((src/'score.json').read_text())
groups=collections.defaultdict(list)
for b in scores['blocks']:
    for row in map(json.loads,gzip.open(src.parents[1]/b['path'])):
        if row['i']<0:continue
        r=row['response']
        error=r['wall_ms']-r['search_budget_us']/1000
        rtt=row['rtt_ns']/1e6
        tail=rtt-r['request_wall_ms']
        overhead=r['request_wall_ms']-r['wall_ms']
        post=overhead-(8000-r['search_budget_us']-1250)/1000 if row['scope']=='request' else None
        groups[(b['key'],row['side'])].append(dict(lane=row['lane'],controller=r['controller_mode'],seed=row['seed'],i=row['i'],excess_ms=error,search=r['wall_ms'],rtt=rtt,post_estimate_ms=post,server_extra_ms=overhead,wire_tail_ms=tail,block0_overrun=r['block0_overrun'],block0=r['block0_ms'],prefetch=r['prefetch0_ms'],sims=r['sims_total'],blocks=r['blocks'],budget_us=r['search_budget_us']))
out={}
for (key,side),rows in groups.items():
    metric='search' if '.search.' in key else 'rtt'
    over=[r for r in rows if r[metric]>8]
    data=dict(n=len(rows),exceeded=len(over),gt12=sum(r['search']>12 for r in rows),
              first_stage=sum(r['block0_overrun'] for r in over),prefetch_gt8=sum(r['prefetch']>8 for r in over),wire_tail_gt1=sum(r['wire_tail_ms']>1 for r in over),
              worst=sorted(rows,key=lambda x:-x[metric])[:12],lanes=dict(collections.Counter(r['lane'] for r in over)))
    out[key+'.'+side]=data
    print(key,side,len(over),data['gt12'],data['first_stage'],data['prefetch_gt8'],data['wire_tail_gt1'],round(data['worst'][0][metric],3))
(src/'tails.json').write_text(json.dumps(out,indent=1))
