import gzip,json,hashlib,sys,math,collections
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from tools.release.v12_evidence import compare
t=Path(str(Path.cwd())+'_run')
q=t/'attempt-2/C07/raw'
v=t/'attempt-3/C07/raw'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
report={'source':sha(t/'bins/clean-v12'),'gpu':{},'cpu':{}}
for m in ['default','prod']:
    counts=collections.Counter()
    f=iter(map(json.loads,gzip.open(q/(m+'.jsonl.gz'))))
    for a in f:
        b=next(f)
        assert a[1]==b[1] and a[0]!=b[0]
        if a[1]['cmd']!='move':
            assert a[2]==b[2]
            continue
        if a[2].get('error_code'):
            assert a[2]['error_code']==b[2]['error_code']=='terminal_state'
            counts['terminal']+=1
            continue
        assert not b[2].get("error_code") and all(a[2][k]==b[2][k] for k in 'move chosen_idx move_str visit_probs sims_total blocks root_value'.split())
        vp=a[2]['visit_probs']
        assert vp and abs(math.fsum(x for _,x in vp)-1)<1e-6
        counts['valid']+=1
    assert counts=={'terminal':29,'valid':1250}
    report['cpu'][m]=counts
for model in ['171','174']:
    path=next(q.glob(f'gpu{model}/trial.*/pairs.jsonl.gz'))
    tier=read(next(v.glob(f'wire{model}/trial.*/tier.json')))
    assert tier['binary']==report['source'] and tier['batch_tiers']==[1,12,48]
    counts=read(path.parent/'counts.json')
    expected=[f'{k}.{i}' for k,c in counts.items() for i in range(c['n'])]
    assert len(counts)==216 and all(c['terminal'] or c['n']==8 for c in counts.values())
    sides={'ref':[],'cand':[]}
    masks={}
    requests={}
    for a in map(json.loads,gzip.open(path)):
        k=a['pair']
        assert a['request']['include_visit_probs'] and a['request']['virtual_clock_blocks']==16
        assert requests.setdefault(k,a['request'])==a['request']
        assert masks.setdefault(k,dict(a['legal']))==dict(a['legal'])
        assert a['response']['observer_sha256']==a['observer'] and a['checkpoint']==tier['checkpoint']
        assert a['binary']==(tier['binary'] if a['side']=='cand' else 'e02c77368e3260c054d512059ca977eff39a137b48fe51d11246dd5a2ee6d819')
        sides[a['side']].append((k,a['response']))
    compare(expected,sides['ref'],sides['cand'],tier['checkpoint'],masks)
    report['gpu'][model]=dict(pairs=len(expected),missing=0,differences=0,checkpoint=tier['checkpoint'],tier_error=tier['tier_1_12_48_cuda_graph_max_abs_err'],by_mode={m:sum(k.startswith(m+'.') for k in expected) for m in ('default','warm','cold')})
cells=read(v/'external.json')['cells']
assert len(cells)==19 and len({c['engine'] for c in cells})==8 and all(len(c['rows'])==8 and not c.get('error') for c in cells)
bad=[r for c in cells for r in c['rows'] if r.get('legal') is not True]
assert all(r.get('resignation') or r.get('reason')=='resign' or r.get('move')=='resign' for r in bad)
report['external']=dict(engines=8,probes=152,resigns=len(bad),illegal=0)
for name in ['chess.log','o6.json','o8.json']:
    c=read(q/name)
    assert c['games']==500 and c['mismatches']==0
    report[name]=c
live=read(next(v.glob('live/trial.*/verify_g*.json')))
assert live['G_PROD_01']['passed'] and live['G_PROD_02']['passed']
assert len(list(gzip.open(v/'frames.jsonl.gz')))==576
report.update(frames=288,fixed=read(v/'implementation.json'),inherited='Attempt 2 CPU/GPU, chess and Othello independently checked. Only engine dependencies changed in sparse checkout. Two terminal GNU Go resignations separately counted.',B='removed',rc=False)
print(json.dumps(report['gpu']))
(v.parent/'semantic.json').write_text(json.dumps(report,indent=2))
