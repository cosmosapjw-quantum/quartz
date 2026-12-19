import json,sys,statistics,collections,hashlib
from pathlib import Path
out=Path(sys.argv[1])
reports={}
for path in sorted(out.glob("raw/arms*/trial.*/requests.jsonl")):
 rows=list(map(json.loads,path.open()))
 assert len(rows)==432
 groups=collections.defaultdict(dict)
 for r in rows:
    assert "failed" not in r
    key=(r['lane'],r['opening'],r['mode'])
    assert r["arm"] not in groups[key]
    groups[key][r["arm"]]=r
 assert len(groups)==72
 for key,g in groups.items():
    assert set(g)==set("previous off tail residual forced invalid".split())
    for field in ["checkpoint","observer","request","legal"]:
        assert all(v[field]==g["off"][field] for v in g.values())
    if key[-1]=='virtual':
        for f in ['chosen_idx','visit_probs','root_value','move','sims_total','blocks']:
            assert all(v['response'][f]==g['off']['response'][f] for v in g.values())
    else:
        assert all(g[a]['response']['blocks']<=1 for a in ['invalid','forced'])
 result={}
 for mode in ['search','request']:
    result[mode]={}
    for arm in g:
        sample=[v[arm] for k,v in groups.items() if k[-1]==mode]
        med=lambda f:statistics.median(r["response"][f] for r in sample)
        result[mode][arm]=dict(n=len(sample),blocks=med("blocks"),sims=med("sims_total"),
            search_ms=med('wall_ms'),rtt_ns=statistics.median(r['client_rtt_ns'] for r in sample),
            misses=sum(r['client_rtt_ns']>8000000 for r in sample),block0=sum(r['response']['block0_overrun'] for r in sample))
 reports[path.parents[1].name]=result
print(json.dumps(reports,indent=2))
