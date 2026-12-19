import math,json,gzip,sys,statistics
from pathlib import Path
from collections import defaultdict
import numpy as np
root=Path(sys.argv[1])
design=json.loads((root/'reserve.json').read_text())
identity=json.loads((root.parents[1]/'attempt-7/M03/bindings.json').read_text())
summary={}
for model in ['174','171']:
 trial=next(root.glob(f'raw/policy{model}/trial.*'))
 assert (trial.parent/'done').exists() and (trial/'exit').read_text().strip()=='0'
 sha=next(v for k,v in identity['models'].items() if k.startswith('fit'+model))
 load=[s['load'][0] for s in map(json.loads,(trial/'host.jsonl').open())]
 pairs={}
 for seed in range(2026121541,2026121544):
    raw=list(map(json.loads,gzip.open(trial/f'{seed}-request.jsonl.gz')))
    assert len(raw)==1836
    for i in range(0,len(raw),2):
        x,y=raw[i:i+2]
        assert x['side']!=y['side'] and x['order']==y['order']==[x['side'],y['side']]
        x,y=sorted([x,y],key=lambda r:r['side'],reverse=True)
        assert x['side']=='ref' and y['side']=='cand'
        assert x['opening']==y['opening'] and x['lane']==y['lane'] and x['i']==y['i']
        assert {**x['request'],'budget_reserve_us':1250}==y['request']
        assert x['request']['seed']==seed and x['request']['moves']==x['opening']['moves']
        for d,us in [(x,600),(y,1250)]:
            load.append(d['load'][0])
            a=d['response']
            assert d['binary']==identity['candidate'] and d['checkpoint']==a['evaluator_sha256']==sha
            assert a['observer_sha256']==d['observer']==x['observer'] and d['observer'] in identity['observers'].values()
            assert a['evaluator_loaded'] and a['clock']=='wall' and a['budget_scope']=='request'
            assert a['budget_us']==8000 and a['budget_reserve_us']==us==d['request']['budget_reserve_us']
            assert 0<a['search_budget_us']<=8000-us and d['e2e_ns']>=d['rtt_ns']>0
            assert not {'error','error_code','visit_probs','timeout'}.intersection(a) and 'failure' not in d
        if x['i']<0:continue
        k=(seed,x['lane'],x['i'])
        assert k not in pairs
        pairs[k]=[x,y]
 assert len(pairs)==2700
 lanes=sorted(set(k[1] for k in pairs))
 assert len(lanes)==9
 result=dict(pairs=len(pairs),load=[min(load),max(load)])
 for side,name in enumerate(['control','policy']):
    values={}
    for lane in lanes:
        rows=[pair[side] for k,pair in pairs.items() if k[1]==lane]
        assert len(rows)==300
        rtts=[d['rtt_ns']/1e6 for d in rows]
        responses=[d['response'] for d in rows]
        values[lane]=dict(p95_ms=statistics.quantiles(rtts,n=100,method='inclusive')[94],gt8=sum(t>8 for t in rtts),block0=sum(r['block0_overrun'] for r in responses),sims=sum(r['sims_total'] for r in responses))
    result[name]=dict(worst_p95_ms=max(v['p95_ms'] for v in values.values()),gt8=sum(v['gt8'] for v in values.values()),block0=sum(v['block0'] for v in values.values()),sims=sum(v['sims'] for v in values.values()),lanes=values)
 delta=statistics.median(x['response']['search_budget_us']-y['response']['search_budget_us'] for x,y in pairs.values())
 result['median_search_budget_reduction_us']=delta
 result['work_retained']=result['policy']['sims']/result['control']['sims']
 result['selected_for_diagnostic']=max(load)<=16 and 600<=delta<=700 and result['policy']['worst_p95_ms']<=8 and result['policy']['worst_p95_ms']<result['control']['worst_p95_ms']
 summary[model]=result
 print(model,result['control']['worst_p95_ms'],result['policy']['worst_p95_ms'],result['work_retained'],delta,result['selected_for_diagnostic'])
summary['selected']=all(s['selected_for_diagnostic'] for s in summary.values())
(root/'ablation.json').write_text(json.dumps(summary,indent=2))
