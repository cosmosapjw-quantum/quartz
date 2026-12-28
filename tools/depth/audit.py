"""Recompute the paired table directly from native receipts. Requires Python 3.10+."""
import gzip
import itertools
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
from rules import check

SEEDS = range(291201,291209)
MODES = ('Restore','Cut','Wide')
PAIRS = [('Restore','Wide'), ('Restore','Cut'), ('Cut','Wide')]


def load(directory, which):
    with gzip.open(directory/(which+'.jsonl.gz'),'rt') as f:
        return list(map(json.loads,f))


def measure(ts):
    def total(field):
        return sum(t[field] for t in ts)
    n = total('sims')
    work = [t for t in ts if t['sims']]
    wall = sorted(t['wall'] for t in ts)
    return dict(moves=len(ts), visited=total('active')/len(ts), effective=mean(
        t['sims']**2/t['sumsq'] for t in work), paths=n/len(ts),
        depth=total('plies')/n-1, deep=total('deep')/n,
        skipped=total('legal')-total('kept'), changed=total('changed'),
        used=total('restored_played'), cpu=total('cpu')/1e9,
        wall=sum(wall)/1e9, us=mean(wall)/1e3, p90=wall[math.ceil(.9*len(ts))-1]/1e3,
        late=total('late'), empty=len(ts)-len(work))


def ci(scores, primary):
    assert len(scores)==8
    # t(7) quantiles 0.9875 and 0.975.
    k=2.841244248588 if primary else 2.364624251593
    delta=k*stdev(scores)/math.sqrt(8)
    s=[int(round((x-.5)*24)) for x in scores]
    p=sum(abs(sum(x*z for x,z in zip(s,sign)))>=abs(sum(s))
          for sign in itertools.product([-1,1],repeat=8))/256
    return [mean(scores)-delta,mean(scores)+delta],p


def ratio(x):
    return max(x)/min(x)


def contrast(rows, x, y, train, primary):
    wins, draws, late_games = 0,0,0
    byseed, ordinary=[],[]
    rolled={k:[[],[]] for k in [x,y]}
    for rs in rows:
        strict,terminal=[],[]
        for r in rs:
            if {r['plus'],r['minus']} != {x,y}:
                continue
            sign=1 if r['plus']==x else -1
            strict.append((1+sign*r['scored'])/2)
            terminal.append((1+sign*r['result'])/2)
            valid=True
            for t in r['trace']:
                m=r['plus' if t['player']==1 else 'minus']
                rolled[m][0].append(t)
                if valid:
                    rolled[m][1].append(t)
                    valid=not t['late']
            late_games+=not valid
        assert len(strict)==12
        wins+=strict.count(1)
        draws+=strict.count(.5)
        byseed.append(mean(strict))
        ordinary.append(mean(terminal))
    interval,p=ci(byseed,primary)
    cost={}
    for met in ['cpu','wall']:
        base=train[met]+sum(rs[0]['load_'+met] for rs in rows)/1e9
        times=[sum(t[met] for t in rolled[m][0])/1e9 for m in (x,y)]
        prefix=[sum(t[met] for t in rolled[m][1])/1e9 for m in (x,y)]
        avgs=[times[i]/len(rolled[m][0]) for i,m in enumerate((x,y))]
        cost[met]=dict(base=base, service=times, full=[base+t for t in times],
                       prefix=prefix, total_ratio=ratio([base+t for t in times]),
                       mean_ratio=ratio(avgs),prefix_ratio=ratio([base+t for t in prefix]))
    matched=all(v['total_ratio']<=1.05 and v['mean_ratio']<=1.10 for v in cost.values())
    measures=[measure(rolled[m][0]) for m in (x,y)]
    return dict(score=mean(byseed),strict_wdl=[wins,draws,96-wins-draws],
                terminal=mean(ordinary),seed_scores=byseed,late_games=late_games,
                ci=interval,primary=primary,sign_p=p,matched=matched,cost=cost,
                breadth=[u['visited'] for u in measures],depth=[u['depth'] for u in measures])


def study(root):
    fit=load(root,'fits')
    assert {(f['game'],f['seed']) for f in fit}==set(itertools.product(['g15','o8'],SEEDS))
    assert len(fit)==16 and len({f['data'] for f in fit})==len({f['model'] for f in fit})==16
    assert all(f['games']==1024 and f['steps']==600 and f['parity']<2e-5 for f in fit)
    out=dict(fits=len(fit), parity=max(f['parity'] for f in fit),games=0,passes=0,moves=0,cells={})
    starts={}
    for g,n in [('g15',15),('o8',8)]:
        fs=[f for f in fit if f['game']==g]
        train=dict(rows=sum(f['rows'] for f in fs),cpu=sum(f['cpu'] for f in fs),wall=sum(f['clock'] for f in fs))
        for clock in [3500,7000]:
            data=[load(root,f'{g}-{s}-{clock}') for s in SEEDS]
            whole,first,flips=({m:[] for m in MODES} for _ in range(3))
            diff=[]
            for seed,rs in zip(SEEDS,data):
                assert len(rs)==36 and len({(r['load_cpu'],r['load_wall']) for r in rs})==1
                for i in range(6):
                    games=rs[i*6:i*6+6]
                    assert {(r['plus'],r['minus']) for r in games}==set(itertools.permutations(MODES,2))
                    assert len({r['trace'][0]['signature'] for r in games})==1
                    a={m:[] for m in MODES}
                    for r in games:
                        assert (r['n'],r['width'],r['fixed'],r['time'],r['index'],r['seed'])==(
                            n,4,0,clock*1000,i,601000+(seed-291201)*1000)
                        assert starts.setdefault((g,seed,i),r['opening'])==r['opening']
                        out['games']+=1
                        out['passes']+=check(r)
                        out['moves']+=len(r['trace'])
                        for t in r['trace']:
                            m=r['plus' if t['player']==1 else 'minus']
                            k,N=t['kept'],t['sims']
                            assert k==(t['legal'] if m=='Wide' else min(4,t['legal']))
                            assert not t['changed'] or m=='Restore' and k<t['legal']
                            assert not t['restored_played'] or t['changed']
                            assert 0<=t['active']<=min(k,N) and bool(t['active'])==bool(N)
                            assert N*N<=t['sumsq']*t['active'] and t['sumsq']<=N*N
                            assert 0<=t['frontier']<=N and 0<=t['deep']<=N
                            assert N+2*t['deep']<=t['plies']<=N*t['maxpath']
                            assert 0<=t['prep']<=t['cpu'] and t['wall']>0
                            whole[m].append(t)
                        a[r['plus']].append(r['trace'][0])
                    for m,ts in a.items():
                        assert len(ts)==2 and ts[0]['changed']==ts[1]['changed']
                        first[m]+=ts
                        flips[m].append(ts[0]['action']!=ts[1]['action'])
                    diff.append(mean(x['action']!=y['action'] for x in a['Restore'] for y in a['Cut']))
            cell=dict(train=train, modes={m:measure(whole[m]) for m in MODES},
                      opening={m:dict(**measure(first[m]),disagree=mean(flips[m])) for m in MODES},
                      open_restore_cut=mean(diff),comparisons={})
            for x,y in PAIRS:
                pr=(g=='g15' and clock==7000 and x=='Restore')
                cell['comparisons'][x+'_'+y]=contrast(data,x,y,train,pr)
            out['cells'][f'{g}_{clock}']=cell
    out['distinct_openings']={g:len(set(tuple(v) for (game,_,_),v in starts.items() if game==g))
                              for g in ('g15','o8')}
    assert out['games']==1152
    return out


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Do not disable assertions')
    print(json.dumps(study(Path(sys.argv[1])),indent=2,allow_nan=False))
