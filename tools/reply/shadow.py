"""Audit the two-ply label, a distinct full menu reference and fixed path recommendations."""
import math
import json
import gzip
import sys
import struct
from pathlib import Path
from statistics import mean,stdev
from collections import Counter

def f32(x):
    return struct.unpack('<f',struct.pack('<f',x))[0]

def first(xs):
    return max(range(len(xs)),key=xs.__getitem__)


def validate(v,all_replies):
    assert 1<len(v)<=4 and len({a['key'] for a in v})==len(v)
    w=[f32(a['w']) for a in v]
    best=first(w)
    m=max(x for i,x in enumerate(w) if i!=best)
    for i,a in enumerate(v):
        vals=list(map(f32,a['values']))
        assert all(-1<=x<=1 for x in vals)
        assert len(vals)==(a['total'] if all_replies else min(a['total'],4))
        assert min(vals[:4],default=w[i])==w[i]
        if a['total']<=4:
            continue
        x,y,z=map(f32,a['head'])
        assert x>=y>=z and a['c']==2*(i==0)+(f32(x-z)>2*f32(x-y))
        assert 4<=a['j']<min(a['total'],12)
        if all_replies:
            assert vals[a['j']]==f32(a['proposed'])
        u=f32(max(m-f32(a['proposed']),0)) if i==best else 0.
        yield i,a['c'],a['j']!=4,u


def recover(f):
    groups=[[] for _ in range(13)]
    for moves,v in f['examples']:
        for i,c,other,loss in validate(v,False):
            for key in [0,1+c,5+2*c+other]:
                groups[key].append(loss)
    gate=f['gate']
    for raw,x in zip(groups,[gate['all'],*gate['coarse'],*gate['fine']]):
        assert len(raw)==x['n'] and sum(u>0 for u in raw)==x['flips']
        assert abs(sum(raw)-x['sum'])<1e-9
    return groups


def estimate(bins,c,other):
    def shrink(v,p,g):
        return ((sum(x>0 for x in v)+4*p)/(len(v)+4),(sum(v)+4*g)/(len(v)+4))
    v=bins[0]
    p=(sum(x>0 for x in v)+.5)/(len(v)+1)
    g=sum(v)/max(len(v),1)
    p1,g1=shrink(bins[1+c],p,g)
    p2,g2=shrink(bins[5+2*c+other],p1,g1)
    screen=g1>g/2
    return p,p1,p2,screen,screen and g2>g,g2


def experiment(base,game):
    modes=['Direct','Fifth','Sham','Risk']
    lens=Counter()
    fixed=Counter()
    scores=[]
    folds=[]
    for seed in range(291201,291209):
        fit=json.loads((base/f'{game}-{seed}-fit.json').read_text())
        tr={tuple(m) for m,v in fit['examples']}
        bins=recover(fit)
        g={'seed':seed,'train_events':sum(x>0 for x in bins[0]),'train_n':len(bins[0])}
        with gzip.open(base/f'{game}-{seed}-reference.jsonl.gz','rt') as f:
            cases=list(map(json.loads,f))
        assert len(cases)==128
        obs=[]
        for r in cases:
            assert tuple(r['moves']) not in tr
            v=r['v']
            w=[f32(a['w']) for a in v]
            full=[min(map(f32,a['values']),default=w[i]) for i,a in enumerate(v)]
            d=first(w)
            index={a['key']:i for i,a in enumerate(v)}
            possible=max(full)>full[d]
            lens['positions']+=1
            lens['strict_full']+=possible
            lens['reply_values']+=sum(a['total'] for a in v)
            menus={k:w.copy() for k in modes}
            for i,c,other,loss in validate(v,True):
                a=v[i]
                p,p1,p2,screen,admit,gain=estimate(bins,c,other)
                fired=loss>0
                obs.append([fired,loss,p,p1,p2 if screen else p1,p2,admit])
                lens['eligible']+=1
                lens['admit']+=admit
                lens['screen']+=screen
                lens['event']+=fired
                lens['caught']+=admit and fired
                lens['useful']+=admit and fired and possible
                lens['not_fifth']+=admit and other
                lens['all_gain']+=loss
                lens['caught_gain']+=loss*admit
                fifth=f32(a['values'][4])
                menus['Fifth'][i]=min(w[i],fifth)
                if admit:
                    menus['Sham'][i]=min(w[i],fifth)
                    menus['Risk'][i]=min(w[i],f32(a['proposed']))
            for k,menu in menus.items():
                # Preserve incumbent on ties with another move.
                j=d if menu[d]==max(menu) else first(menu)
                lens[k+'_changes']+=j!=d
                lens[k+'_better']+=full[j]>full[d]
                lens[k+'_worse']+=full[j]<full[d]
                lens[k+'_regret']+=max(full)-full[j]
            keys={m:index[a] for m,a,*_ in r['fixed']}
            assert set(keys)==set(modes)
            for k,j in keys.items():
                old=keys['Direct']
                fixed[k+'_changes']+=j!=old
                fixed[k+'_better']+=full[j]>full[old]
                fixed[k+'_worse']+=full[j]<full[old]
                fixed[k+'_regret']+=max(full)-full[j]
        scores.extend(obs)
        g['brier_delta']=mean((u[0]-u[2])**2-(u[0]-u[4])**2 for u in obs)
        folds.append(g)
    def brier(j):
        return mean((u[0]-u[j])**2 for u in scores)
    vals=[t['brier_delta'] for t in folds]
    half=2.364624251593*stdev(vals)/math.sqrt(8)
    return dict(folds=folds,counts=lens,fixed=fixed,
                pooled_brier=dict(global_rate=brier(2),coarse=brier(3),
                                  deployed=brier(4),always_refined=brier(5)),
                seed_brier_gain=[mean(vals),mean(vals)-half,mean(vals)+half],
                estimated=mean(u[4] for u in scores),observed=mean(u[0] for u in scores))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Do not disable assertions')
    print(json.dumps({g:experiment(Path(sys.argv[1]),g) for g in ['g15','o8']},indent=2))
