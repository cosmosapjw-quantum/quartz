"""Separate line-by-line recount, without using the array assembly or quantile code from c08_score."""
from pathlib import Path
import gzip,sys,json,math,collections,statistics,hashlib
src=Path(sys.argv[1])
root=src.parents[1]
report=json.loads((src/'score.json').read_text())
results=collections.defaultdict(list)
missing=[]
for b in report['blocks']:
    p=root/b['path']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==b['sha256']
    load=[]
    model,scope,band=b['key'].split('.')
    headers=json.loads(p.with_name(b['seed']+'-'+scope+'.json').read_text())
    for row in [headers['start'], headers['end'],*map(json.loads,(p.parent/'host.jsonl').open())]:
        if headers['start']['time']<=row['time']<=headers['end']['time']:load.append(row['load'][0])
    pairs=collections.defaultdict(dict)
    for i,line in enumerate(gzip.open(p),1):
        d=json.loads(line)
        load.append(d['load'][0])
        if d['i']<0:continue
        tag=d['lane'],d['i']
        assert d['side'] not in pairs[tag]
        pairs[tag][d['side']]=d['request']
        r=d['response']
        results[b['key'],d['side'],d['lane']].append((r['wall_ms'],r['request_wall_ms'],d['rtt_ns']/1000000,d['e2e_ns']/1000000,r['sims_total'],r['block0_overrun']))
    assert len(pairs)==900 and all(v['cand']==v['ref'] for v in pairs.values())
    assert [min(load),max(load)]==b['load']
    assert ('low' if all(x<=16 for x in load) else 'shared' if all(16<x<=40 for x in load) else 'mixed_or_outside')==band
checks=0
for key,data in report['groups'].items():
    for side in ('ref','cand'):
        group=data[side]
        for j,name in enumerate(('search_ms','server_ms','rtt_ms','e2e_ms','sims')):
            p95=[]
            for lane,r in group['lanes'].items():
                xs=sorted(row[j] for row in results[key,side,lane])
                assert len(xs)==100*data['n_blocks']
                a=r[name]
                q=statistics.quantiles(xs,n=100,method='inclusive')
                assert all(math.isclose(x,y,abs_tol=1e-10) for x,y in zip((a['mean'],a['p50'],a['p95'],a['p99'],a['max']),(statistics.mean(xs),q[49],q[94],q[98],max(xs))))
                if j<4:assert a['gt8']==sum(x>8 for x in xs) and a['gt12']==sum(x>12 for x in xs)
                p95.append(q[94])
                checks+=1
            if j<4:assert math.isclose(max(p95),group[name]['worst'],abs_tol=1e-10)
        assert group['all']['block0_count']==sum(x[-1] for lane in group['lanes'] for x in results[key,side,lane])
for model in ('171','174'):
    for scope in ('search','request'):
        for band in ('shared','low'):
            k=f'{model}.{scope}.{band}'
            if report['groups'].get(k,{}).get('n_blocks',0)<5:missing.append(k)
result=dict(independent_arithmetic_checks=checks,blocks=len(report['blocks']),missing_strata=missing,complete=not missing,release=False)
print(json.dumps(result))
(src/'independent.json').write_text(json.dumps(result,indent=2))
if missing:sys.exit(2)
