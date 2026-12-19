"""Strict diagnostic replay. Run only after designated batches complete. Incomplete trials are never dropped."""
import hashlib,gzip,math,json,sys,collections
from pathlib import Path
import numpy as np
from c08_p8_guards import check
from c05_schedule import openings
root=Path(sys.argv[1])
dest=Path(sys.argv[2])
families=[['tictactoe'],['othello6','othello8'],['gravity_connect4'],['hex5'],['chess'],['gomoku7','gomoku15_omok'],['go9_cn']]
lanes=sum(families,[])
metrics=['search_ms','server_ms','rtt_ms','e2e_ms','rtt_minus_server_ms','server_minus_search_ms','sims','block0_ms','block0_overrun','blocks','gpu_blocks','prefetch0_ms','search_budget_us']
sides=['ref','cand']
known=['e02c77368e3260c054d512059ca977eff39a137b48fe51d11246dd5a2ee6d819','d39ed07be322b1e9259f9124e55086f6769605db40041ced6024ea705325f42e']
models={'724cf08dcf13ce46f82d36a75081f225ddf9faf59beb7895fc00eb444418e1a8':'171','a49e83e230a6ebec3e85d2c171d752e7c7a3494ef24243d0ffafdd2a1c42c7ca':'174'}
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def stats(a):
    a=np.ravel(a)
    assert np.isfinite(a).all()
    median,p95,p99=np.percentile(a,[50,95,99],method='linear')
    return dict(mean=a.mean(),p50=median,p95=p95,p99=p99,max=a.max(),n=int(a.size))
def metrics_for(arr):
    data={k:stats(arr[...,i]) for i,k in enumerate(metrics)}
    for i in range(4):
        data[metrics[i]].update(gt8=int((arr[...,i]>8).sum()),gt12=int((arr[...,i]>12).sum()))
    data['block0_count']=int(arr[...,8].sum())
    return data
def macro(x):
    return np.mean([np.mean([x[lanes.index(l)] for l in fam]) for fam in families])
def bootstrap(a):
    # B x 2 x 9 x 100. Common block draws keep all arms, openings and lanes together.
    n=len(a)
    rng=np.random.default_rng(2026121549)
    wi=[]
    for j in range(100):
        sample=a[rng.integers(n,size=(20,n))]
        p=np.percentile(sample,95,axis=(1,4),method='linear')
        wi.append(p.max(axis=2))
    w=np.concatenate(wi)
    ci=lambda v:np.percentile(v,[2.5,97.5]).tolist()
    return dict(ref=ci(w[:,0]),cand=ci(w[:,1]),paired_delta=ci(w[:,1]-w[:,0]))
identity=read(root/'inputs.json')
assert [identity['control'],identity['candidate']]==known
assert set(identity['models'].values())==set(models)
observers=set(identity['observers'].values())
groups=collections.defaultdict(list)
records=[]
seen=set()
for trial in sorted((root/'raw').glob('*/trial.*')):
    assert (trial.parent/'done').exists() and (trial/'exit').read_text().strip()=='0',trial
    telemetry=list(map(json.loads,(trial/'host.jsonl').open()))
    completed=list(trial.glob('*.jsonl.gz'))
    assert completed and len(completed)==len(list(trial.glob('20*.json')))
    for path in sorted(completed):
        seed,scope=path.name.split('.')[0].split('-')
        meta=read(path.with_name(seed+'-'+scope+'.json'))
        host=[meta['start']]+[h for h in telemetry if meta['start']['time']<=h['time']<=meta['end']['time']]+[meta['end']]
        loads=[h['load'][0] for h in host]
        raw=list(map(json.loads,gzip.open(path)))
        schedules={l:openings(l,int(seed),'confirmation',100) for l in lanes}
        assert len(raw)==1836
        model=models[raw[0]['checkpoint']]
        token=(model,scope,seed)
        assert token not in seen
        seen.add(token)
        arr=np.full((2,9,100,len(metrics)),np.nan)
        traced=set()
        with gzip.open(dest/(model+'-'+seed+'-'+scope+'.index.gz'),'xt',compresslevel=1) as idx:
            for i in range(0,len(raw),2):
                pair=raw[i:i+2]
                a,b=pair
                assert a['order']==b['order']==[a['side'],b['side']] and set(a['order'])==set(sides)
                assert all(a[k]==b[k] for k in ['request','observer','checkpoint','opening','i','lane'])
                req=a['request']
                lane=a['lane']
                op=a['opening']
                j=a['i']
                assert op==schedules[lane][max(j,0)]
                assert (lane,j) not in traced and -2<=j<100
                traced.add((lane,j))
                assert req['game']==lane and req['moves']==op['moves'] and req['seed']==int(seed) and req['budget_us']==8000 and req['hard_budget'] is True and req['budget_scope']==scope
                assert req['controller_mode']==('fixed' if j%2 else 'quartz_prod')
                if scope=='request':assert req['budget_reserve_us']==1250
                hashed=hashlib.sha256((json.dumps(req,separators=(',',':'))+'\n').encode()).hexdigest()
                print(json.dumps([f'{model}.{seed}.{scope}.{lane}.{j}',i+1,i+2,hashed,op['open_plies'],op['next_player']]),file=idx)
                for row in pair:
                    loads.append(row['load'][0])
                    side=sides.index(row['side'])
                    assert row['observer'] in observers and row['binary']==known[side] and row['scope']==scope and row['seed']==int(seed)
                    r=row['response']
                    check(row,row['checkpoint'],a['observer'],scope,known[side])
                    assert not {'error','error_code','visit_probs','timeout'}.intersection(r) and 'failure' not in row
                    assert r['evaluator_loaded'] and r['evaluator_sha256']==row['checkpoint'] and models[row['checkpoint']]==model
                    assert r['observer_sha256']==row['observer'] and r['clock']=='wall' and r['budget_scope']==scope
                    assert row['e2e_ns']>=row['rtt_ns']>0
                    if j<0:continue
                    s,w,t=r['wall_ms'],r['request_wall_ms'],row['rtt_ns']/1e6
                    arr[side,lanes.index(lane),j]=[s,w,t,row['e2e_ns']/1e6,t-w,w-s,r['sims_total'],r['block0_ms'],r['block0_overrun'],r['blocks'],r['gpu_blocks'],r['prefetch0_ms'],r['search_budget_us']]
        assert np.isfinite(arr).all()
        assert all(sum(row['side']=='cand' for row in raw[::2] if row['lane']==lane and row['i']>=0)==50 for lane in lanes)
        band='low' if max(loads)<=16 else 'shared' if min(loads)>16 and max(loads)<=40 else 'mixed_or_outside'
        key=f'{model}.{scope}.{band}'
        groups[key].append(arr)
        records.append(dict(key=key,seed=seed,path=str(path.relative_to(root)),sha256=sha(path),load=[min(loads),max(loads)],peak_device_mib_sampled=max(float(h['gpu'].split(',')[1]) for h in host),peak_reserved_mib=meta['peak_reserved']/2**20))
expected={(model,scope,str(seed)) for model in models.values() for scope in ['request'] for seed in [2026121556, 2026121557, 2026121558, 2026121559, 2026121560, 2026121561, 2026121562]}
assert expected<=seen,(expected-seen)
out=dict(blocks=records,groups={},missing=0,decision='diagnostic_only',instrumentation=dict(trace=False,block_queue_tiers_transfer_prediction=None,reason='Wall protocol has no per-block events. Detailed instrumentation kept off in timed runs. C05 separate instrumented trials.',index='pair, first and second 1-based raw line, wire input SHA256, opening ply, side to move'))
for key,arrays in groups.items():
    a=np.stack(arrays)
    result=dict(n_blocks=len(arrays),n_pairs=len(arrays)*900)
    for i,side in enumerate(sides):
        x=a[:,i]
        lane_data={lane:metrics_for(x[:,l]) for l,lane in enumerate(lanes)}
        detail=dict(lanes=lane_data,all=metrics_for(x),quartz_prod=metrics_for(x[:,:,::2]),fixed=metrics_for(x[:,:,1::2]))
        for k in metrics[:4]:
            p=[lane_data[l][k]['p95'] for l in lanes]
            detail[k]=dict(worst=max(p),lane=lanes[np.argmax(p)],family_macro=macro(p))
        result[side]=detail
    if len(a)>=5:
        result['paired_bootstrap']={metrics[i]:bootstrap(a[...,i]) for i in [0,2]}
    out['groups'][key]=result
    print(key,len(a),*[result['cand'][m]['worst'] for m in ['search_ms','rtt_ms']],result['cand']['all']['search_ms']['gt12'],result['cand']['all']['block0_count'],flush=True)
(dest/'score.json').write_text(json.dumps(out,indent=1))
