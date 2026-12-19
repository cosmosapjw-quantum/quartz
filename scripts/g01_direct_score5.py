"""Colour-swap opening clusters. Retain worst/best completion bounds. Rebuild score from terminal outcomes."""
from c05_schedule import openings as schedule
import numpy as np,json,gzip,sys,collections
from pathlib import Path
root=Path(sys.argv[1])
n=int(sys.argv[2])
rng=np.random.default_rng(2026121628)
families=['tictactoe','othello6 othello8','gravity_connect4','hex5','chess','gomoku7 gomoku15_omok','go9_cn']
out={}
samples={}
for lane in ' '.join(families).split():
    base=root/f'raw/direct{n}'/lane
    assert (base/'done').is_file()
    trial=next(base.glob('trial.*'))
    assert (trial/'exit').read_text().strip()=='0'
    m=json.loads((trial/'manifest.json').read_text())
    assert m['lane']==lane and m['n']==n
    assert m['openings']==schedule(lane,m['seed'],'exploration' if n!=192 else 'confirmation',n)
    rows=list(map(json.loads,(trial/'pairs.jsonl').open()))
    assert len(rows)==n
    grouped=collections.defaultdict(list)
    counts=collections.Counter()
    requests=iter(map(json.loads,gzip.open(trial/'moves.jsonl.gz')))
    for _ in range(2):assert next(requests)['pair']==-1
    for j,r in enumerate(rows):
        op=m['openings'][j]
        assert r['pair_id']==j and r['opening_hash']==op['opening_hash']
        assert len(r['games'])==2
        for swap,g in enumerate(r['games']):
            a=1-2*swap
            assert g['swap']==bool(swap) and g['a_player']==a
            for _ in range(2):assert next(requests)['request']['cmd']=='configure_prod'
            p=op['next_player']
            moves=op['moves'].copy()
            status='cap'
            for i in range(g['a_moves']+g['b_moves']):
                row=next(requests)
                assert row['pair']==j and row['side']==('S' if p==a else ('off' if n==14 else 'v110'))
                q,b=row['request'],row['response']
                assert q['moves']==moves and row['rtt_ns']>0
                if n==14:assert q['budget_reserve_us']==(1250 if p==a else 600) and b['budget_scope']=='request'
                assert b['observer_sha256']==m['observer'] and b['evaluator_sha256']==m['model']
                moves.append(b['move_str'] if lane=='chess' else b['chosen_idx'])
                if b['next_is_terminal']:
                    assert i+1==g['a_moves']+g['b_moves']
                    z=b['next_outcome_p1']*a
                    assert z in (-1,0,1)
                    status={-1:'loss',0:'draw',1:'win'}[z]
                    break
                p=b['next_player']
            assert status==g['status'] and moves==g['moves']
            counts[status]+=1
            grouped[r['opening_hash']].append(status)
    assert next(requests,None) is None
    clusters=np.array([[v.count('win')+.5*v.count('draw'),v.count('cap'),len(v)] for v in grouped.values()])
    z=clusters.sum(axis=0)
    s=clusters[rng.integers(len(clusters),size=(10000,len(clusters)))].sum(axis=1)
    samples[lane]=s[:,0]/s[:,2]
    out[lane]=dict(status=counts,clusters=len(clusters),bounds=[z[0]/z[2],(z[0]+z[1])/z[2]],terminal_only=z[0]/(z[2]-z[1]) if z[2]>z[1] else None)
def macro(values):
    return np.mean([np.mean([values[l] for l in f.split()],axis=0) for f in families],axis=0)
lo=float(np.percentile(macro(samples),5))
summary=dict(lanes=out,games=n*18,family_macro_bounds=macro({k:v['bounds'] for k,v in out.items()}).tolist(),lower95=lo,passed=n==192 and lo>=.48)
print(json.dumps(summary))
(root/f'direct{n}.json').write_text(json.dumps(summary,indent=1))
