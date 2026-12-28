"""Recompute the two exploratory families, retaining all failed requests."""
import itertools
import json
from pathlib import Path
from statistics import mean
import sys
from audit import load,contrast,measure,check,MODES,PAIRS,SEEDS


def metrics(ts):
    return dict(**measure(ts),ties=sum(t['ties']>1 for t in ts),
                skipped_below=sum(t['skipped_below'] for t in ts),
                swaps_below=sum(t['swaps_below'] for t in ts))


def study(base,root):
    fit=load(base,'fits')
    out=dict(games=0,passes=0,moves=0,cells={})
    starts={}
    for g,n in [('g15',15),('o8',8)]:
        fs=[f for f in fit if f['game']==g]
        assert len(fs)==8
        train=dict(rows=sum(f['rows'] for f in fs),cpu=sum(f['cpu'] for f in fs),wall=sum(f['clock'] for f in fs))
        old={tuple(r['opening']) for seed in SEEDS for r in load(base,f'{g}-{seed}-7000')}
        for plan,name in [('value','ValueTie'),('layers','Layers')]:
            modes=MODES+(('Root',) if plan=='layers' else ())
            pairs=PAIRS+([('Restore','Root')] if plan=='layers' else [])
            ordered=set(pairs+[(y,x) for x,y in pairs])
            data=[load(root,f'{g}-{s}-{plan}') for s in SEEDS]
            whole,first=({m:[] for m in modes} for _ in range(2))
            for seed,rs in zip(SEEDS,data):
                w=len(ordered)
                assert len(rs)==w*6 and len({(r['load_cpu'],r['load_wall']) for r in rs})==1
                for i in range(6):
                    games=rs[i*w:(i+1)*w]
                    assert {(r['plus'],r['minus']) for r in games}==ordered
                    assert len({r['trace'][0]['signature'] for r in games})==1
                    for r in games:
                        assert (r['plan'],r['n'],r['width'],r['fixed'],r['time'],r['index'],r['seed'])==(
                            name,n,4,0,7000000,i,801000+(seed-291201)*1000)
                        op=tuple(r['opening'])
                        assert starts.setdefault((g,seed,i),op)==op and op not in old
                        out['games']+=1
                        out['passes']+=check(r)
                        out['moves']+=len(r['trace'])
                        for t in r['trace']:
                            m=r['plus' if t['player']==1 else 'minus']
                            k,N=t['kept'],t['sims']
                            assert k==(t['legal'] if m=='Wide' else min(4,t['legal']))
                            assert not t['changed'] or m in ('Restore','Root') and k<t['legal']
                            assert not t['restored_played'] or t['changed']
                            assert 0<=t['active']<=min(k,N) and bool(t['active'])==bool(N)
                            assert N*N<=t['sumsq']*t['active'] and t['sumsq']<=N*N
                            assert 0<=t['frontier']<=N and 0<=t['deep']<=N
                            assert N+2*t['deep']<=t['plies']<=N*t['maxpath']
                            assert 0<=t['prep']<=t['cpu'] and t['wall']>0
                            assert 1<=t['ties']<=k
                            if N and N==t['active']:
                                assert t['ties']==N
                            if m in ('Root','Wide') or plan=='value':
                                assert t['skipped_below']==0
                            assert t['swaps_below']<=t['skipped_below']
                            assert not t['swaps_below'] or m=='Restore'
                            whole[m].append(t)
                        first[r['plus']].append(r['trace'][0])
            cell=dict(train=train,modes={m:metrics(whole[m]) for m in modes},
                      opening={m:metrics(first[m]) for m in modes},comparisons={})
            for x,y in pairs:
                cell['comparisons'][x+'_'+y]=contrast(data,x,y,train,False)
            out['cells'][f'{g}_{plan}']=cell
    out['distinct_openings']={g:len(set(v for (game,_,_),v in starts.items() if game==g))
                              for g in ('g15','o8')}
    assert out['games']==1344
    return out


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Do not disable assertions')
    print(json.dumps(study(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))
