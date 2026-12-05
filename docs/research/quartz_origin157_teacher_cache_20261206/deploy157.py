#!/usr/bin/env python3
"""Source-locked researcher-facing native model inference and horizon policy."""
import argparse,json,sys,time
from pathlib import Path
import research157 as r

def binding_scope(lane,resource,queries):
    """A missing/unknown horizon always takes the retained legacy fallback."""
    path=r.RUN/'analysis157/BINDING_SELECTION157.json'
    if queries not in (1,2,8,32) or not path.exists():
        return {'scope':'legacy155','reason':'unknown_horizon_or_no_frozen_selector'}
    # Analysis module owns the source-bound schema and selection verification.
    import analyze157
    if not hasattr(analyze157,'scope_for'):
        return {'scope':'legacy155','reason':'selector_consumer_not_exposed'}
    return analyze157.scope_for(lane,resource,queries)

def catalog():
    r.guard();rows=[]
    for lane in r.lanes():
        for sd in r.SEEDS:
            for label in r.LABELS:
                p=r.model(lane,sd,label);fit=r.read(p.with_suffix('.fit.json'))
                assert fit['final_sha256']==r.sha(p) and fit['status']=='completed' and fit['updates']==48
                rows.append({'lane':lane,'family':r.family(lane),'seed':sd,'label':label,'path':str(p),'sha256':r.sha(p),
                    'teacher':fit['teacher'],'training_inference_checked':fit['inference'],'primary_final_steps':48})
    value={'schema':'origin157_research_model_catalog/v1','plan_sha256':r.sha(r.PLAN),'models':rows,
        'common_search':r.ARMS['F'],'promotion':'research variants; original P2 target not declared achieved'}
    r.write(r.D/'DEPLOYMENT157.json',value);return {'models':len(rows),'lanes':len(r.lanes()),'catalog':str(r.D/'DEPLOYMENT157.json')}

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['catalog','search']);p.add_argument('--lane');p.add_argument('--label',default='F',choices=r.LABELS)
    p.add_argument('--seed',type=int,default=1575101,choices=r.SEEDS);p.add_argument('--history',default='[]');p.add_argument('--logical',type=int,default=32)
    a=p.parse_args()
    if a.mode=='catalog':print(json.dumps(catalog()));return
    assert a.lane in r.lanes() and 1<=a.logical<=4096
    r.guard();model=r.model(a.lane,a.seed,a.label);fit=r.read(model.with_suffix('.fit.json'))
    assert fit['final_sha256']==r.sha(model) and fit['plan_sha256']==r.sha(r.PLAN)
    log=r.RUN/'deployment157'/f'{a.lane}-{a.label}-{time.time_ns()}.jsonl';n=r.Native(log)
    try:
        state=n.open(a.lane,json.loads(a.history),features=True)
        answer=n.search(r.ARMS['F'],model,a.logical,r.seed('deploy',a.lane,a.seed,a.label),resource='fixed_logical')
    finally:life=n.close()
    assert life['exit_code']==0
    print(json.dumps({'model_sha256':r.sha(model),'plan_sha256':r.sha(r.PLAN),'state':state,'answer':answer,'process':life}))
if __name__=='__main__':main()
