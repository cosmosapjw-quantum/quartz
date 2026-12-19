"""Cost, work and tail statistics by side, using every move. No cap adjudication."""
import sys,json,gzip,collections
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
n=int(sys.argv[2])
x=json.loads((root/f'direct{n}.json').read_text())
out={}
for lane in x['lanes']:
    d=root/f'raw/direct{n}'/lane
    assert (d/'done').exists()
    results=collections.defaultdict(list)
    trial=next(p.parent for p in d.glob('trial.*/exit') if p.read_text().strip()=='0')
    for row in map(json.loads,gzip.open(trial/'moves.jsonl.gz')):
        if row['request']['cmd']!='move':continue
        b=row['response']
        results[row['side']].append([b['sims_total'],b['wall_ms'],row['rtt_ns']*1e-6,b['blocks'],row['load'][0]])
    assert len(results)==2
    out[lane]={}
    for side,rows in results.items():
        a=np.array(rows)
        assert np.isfinite(a).all()
        out[lane][side]=dict(moves=len(rows),mean_sims=a[:,0].mean(),mean_blocks=a[:,3].mean(),search_ms_p95=np.percentile(a[:,1],95),rtt_ms_p95=np.percentile(a[:,2],95),rtt_over_8=int((a[:,2]>8).sum()),load_range=[a[:,4].min(),a[:,4].max()])
opponent='off' if n==14 else 'v110'
groups=['tictactoe','othello6 othello8','gravity_connect4','hex5','chess','gomoku7 gomoku15_omok','go9_cn']
def mean(arm,k):
    return np.mean([np.mean([out[l][arm][k] for l in group.split()]) for group in groups])
z={k:{arm:mean(arm,k) for arm in ['S',opponent]} for k in ('mean_sims','mean_blocks','search_ms_p95','rtt_ms_p95')}
print(z)
(root/f'work{n}.json').write_text(json.dumps(dict(lanes=out,family_macro=z,scope='request' if n==14 else 'search',adaptation='Actual trajectories, not a fixed-work microbenchmark.'),indent=1))
