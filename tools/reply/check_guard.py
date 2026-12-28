"""Independently replay all guarded games, retaining calibration only for GuardRisk."""
import json,itertools,sys
from collections import Counter
from pathlib import Path
from analyze import check,load,compare,measure,validate_tick,SEEDS,GAMES

ARMS=['GuardRisk','GuardDirect','OwnOnly']


def verify(main,base,results):
    meta=json.loads((results/'env.json').read_text())
    assert meta['cpu']==json.loads((base/'env.json').read_text())['cpu']
    out=dict(games=0,passes=0,moves=0,cells={})
    for g,n in GAMES.items():
        blocks=[]
        counts={a:Counter() for a in ARMS}
        traces={a:[] for a in ARMS}
        old={tuple(r['opening']) for s in SEEDS for r in load(base,f'{g}-{s}-7000')}
        new=set()
        for seed in SEEDS:
            rs=load(results,f'{g}-{seed}')
            assert len(rs)==36 and len(set((r['load_cpu'],r['load_wall']) for r in rs))==1
            blocks.append(rs)
            for i in range(6):
                batch=[r for r in rs if r['index']==i]
                assert len(batch)==6 and {(r['plus'],r['minus']) for r in batch}==set(itertools.permutations(ARMS,2))
                assert len({(tuple(r['opening']),r['trace'][0]['signature']) for r in batch})==1
                for r in batch:
                    assert (r['n'],r['time'],r['width'],r['seed'],r['fixed'])==(n,7000000,4,7101000+(seed-291201)*1000,0)
                    new.add(tuple(r['opening']))
                    out['passes']+=check(r)
                    out['games']+=1
                    for idx,t in enumerate(r['trace']):
                        out['moves']+=1
                        arm=r['plus' if t['player']==1 else 'minus']
                        h=t['guard']
                        counts[arm].update(h)
                        traces[arm].append(t)
                        assert 1<=h['inspected']<=t['legal']
                        if h['immediate']:
                            assert idx==len(r['trace'])-1 and r['result']==t['player']
                        else:
                            assert h['inspected']==t['legal']
                        assert 0<=h['rescued']<=t['added']
                        assert h['rescued']+h['represented']+t['screens']<=t['eligible']
                        if arm=='OwnOnly':
                            assert h['reply_tests']==h['rescued']==h['represented']==t['added']==0
                        if arm!='GuardRisk':
                            assert t['screens']==0 and t['added']==h['rescued']
                        assert t['added']<=t['screens']+h['rescued']
                        validate_tick(dict(t,screens=t['screens']+h['rescued']),"Risk")
        assert not old.intersection(new)
        fits=[r for r in load(main,'fits') if r['game']==g]
        train=dict(cpu=sum(f['cpu'] for f in fits),wall=sum(f['clock'] for f in fits))
        gates=[json.loads((base/f"{g}-{s}-fit.json").read_text()) for s in SEEDS]
        calibration={k:sum(f[k] for f in gates)/1e9 for k in ('cpu','wall')}
        cell=dict(distinct=len(new),counts=counts,modes={a:measure(t) for a,t in traces.items()},comparisons={})
        for a,b in itertools.combinations(ARMS,2):
            alias={a:'Risk',b:'Direct'}
            # Adapt only the arm labels to the paired score function.
            games=[[dict(r,plus=alias[r['plus']],minus=alias[r['minus']]) for r in batch
                    if {r['plus'],r['minus']}=={a,b}] for batch in blocks]
            res=compare(games,'Direct',train,calibration if a=='GuardRisk' else {'cpu':0.,'wall':0.},False)
            res['modes']={a:res['modes']['Risk'],b:res['modes']['Direct']}
            cell['comparisons'][a+'_'+b]=res
        out['cells'][g]=cell
    assert out['games']==576
    return out


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(verify(*map(Path,sys.argv[1:])),indent=1,allow_nan=False))
