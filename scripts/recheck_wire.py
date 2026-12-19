"""Independent wire-file checks, deliberately not importing the producer or the gate scorers."""
from pathlib import Path
import hashlib,json,sys,gzip,math,collections,statistics
import numpy as np
def read(p):return json.loads(p.read_text())
def digest(b):return hashlib.sha256(b).hexdigest()
def unpack(p):
    with gzip.open(p) as f:yield from map(json.loads,f)
t=Path(str(Path.cwd())+'_run')
u=Path.cwd().parent/'quartz_v110_release_20261215_run'
a=t/'attempt-5'
data=read(a/'C08/inputs.json')
binary=data['candidate']
assert digest((t/'bins/clean-v12').read_bytes())==binary
for folder,field in [('models','models'),('observers','observers')]:
    for name,h in data[field].items():assert digest((u/'assets'/folder/name).read_bytes())==h
report={}
history={digest(b):json.loads(b) for b in (u/'v12/history.jsonl').read_bytes().splitlines(keepends=True)}
failure=(u/'v12/cands/gpu_ab_c14_vs_v110.json').read_bytes()
failed=json.loads(failure)
assert len(failed['lanes']['go9_cn']['mismatches'])==26
prev=None
blocked=set()
for ev in map(json.loads,(t/'attempt-1/C05/events.jsonl').open()):
    assert ev['prev']==prev
    prev=ev.pop('event_id')
    assert prev==digest(json.dumps(ev,sort_keys=True,separators=(',',':')).encode())
    assert set(ev['refs'])<=history.keys()
    if ev['type']=='WITHDRAWN':
        h,=ev['refs']
        x=history[h]
        assert x['accepted_equivalence'] is True and x['sha256']==failed['cand']['sha256']
        assert ev['evidence'][1]['sha256']==digest(failure)
        blocked.add(x['tag'])
assert blocked=={'c14','c14_vs_v110'}
weights=read(t/'attempt-1/C05/weights.json')
assert not weights['gpu_rewards'] and not blocked.intersection(x['cpu_comparator'] for x in weights['proposals'])
assert len(weights['proposals'])==32 and not any(x['operator']=='teacher_transfer' for x in weights['proposals'])
report['withdrawn']=sorted(blocked)
report['virtual']={}
for model in ('171','174'):
    p,=(t/'attempt-2/C07/raw').glob(f'gpu{model}/trial.*/pairs.jsonl.gz')
    ck,=[h for k,h in data['models'].items() if k.startswith('fit'+model)]
    pairs=collections.defaultdict(dict)
    for x in unpack(p):
        q,r=x['request'],x['response']
        k=x['pair']
        assert x['side'] not in pairs[k] and q['include_visit_probs'] is True
        assert r['evaluator_loaded'] and r['evaluator_sha256']==ck and r['weights_digest']==int(ck[:16],16)
        legal=dict(x['legal'])
        assert legal[r['chosen_idx']]==[r['move'],r['move_str']]
        v=r['visit_probs']
        assert 0<len(v)==len(dict(v)) and all(type(i)==int and i in legal and 0<=x<=1 for i,x in v)
        assert abs(math.fsum(x for i,x in v)-1)<1.e-6
        assert not {'timeout','error','error_code'}&r.keys()
        pairs[k][x['side']]=(q,x['legal'],*[r[f] for f in 'move chosen_idx move_str visit_probs sims_total blocks root_value observer_sha256'.split()])
    assert all(set(v)=={'cand','ref'} and v['cand']==v['ref'] for v in pairs.values())
    assert len(pairs)=={'171':1716,'174':1706}[model]
    report['virtual'][model]=len(pairs)
w=a/'C08'
lock=read(w/'sample_lock.json')
c=w/'confirm'
results=read(w/'confirmation.json')
report['p8']={}
for model in ('171','174'):
    ck,=[h for k,h in data['models'].items() if k.startswith('fit'+model)]
    trials,=(c/'raw'/('independent'+model)).glob('trial.*')
    telemetry=list(map(json.loads,(trials/'host.jsonl').open()))
    assert max(r['load'][0] for r in telemetry)<=16
    dist=[]
    for seed in lock['seeds']:
        pairs=collections.defaultdict(dict)
        for r in unpack(trials/(str(seed)+'-request.jsonl.gz')):
            k=(r['lane'],r['i'])
            side=r['side']
            assert side not in pairs[k] and not {'timeout','failure','error'}&r.keys()
            b=r['response']
            assert not {'timeout','error','error_code'}&b.keys()
            assert b['evaluator_sha256']==ck and b['budget_reserve_us']==1250
            assert r['binary']==data['candidate' if side=='cand' else 'control']
            assert r['e2e_ns']>=r['rtt_ns']>0
            pairs[k][side]=r
        assert len(pairs)==918
        by=collections.defaultdict(list)
        for (lane,i),p in pairs.items():
            assert p['ref']['request']==p['cand']['request']
            if i>=0:by[lane].append(p['cand']['rtt_ns'])
        assert len(by)==9 and all(len(v)==100 for v in by.values())
        dist.append([by[l] for l in sorted(by)])
    x=np.array(dist)
    def tail(x):
        rows=np.sort(x.transpose(1,0,2).reshape(9,-1),axis=1)
        k=(rows.shape[1]-1)*.95
        return max(rows[:,int(k)]*(1-k%1)+rows[:,math.ceil(k)]*(k%1))/1e6
    p95=tail(x)
    samples=[tail(x[idx]) for idx in np.random.default_rng(2026121549).integers(len(x),size=(2000,len(x)))]
    bounds=statistics.quantiles(samples,n=40,method='inclusive')
    rec=results['P8'][model+'.request.low']
    assert abs(p95-rec['worst']['worst'])<1e-10
    assert np.allclose([bounds[0],bounds[-1]],rec['interval'],atol=1e-10,rtol=0) and bounds[-1]<=8
    report['p8'][model]=dict(point=p95,upper=bounds[-1])
print(json.dumps(report))
