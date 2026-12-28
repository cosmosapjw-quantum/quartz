"""Verify compiled decisions independently by replaying the full policy class."""
import sys, json, math
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'reply'))
from analyze import (GAMES, SEEDS, SCHEDULE, OPPONENTS, NS, check, compare, load,
                     validate_tick, measure, MODES)
from shadow import f32, first, validate, estimate
from check_joint import labels


def data(v,full):
    w=[f32(a['w']) for a in v]
    z=w.copy()
    b=first(w)
    index={}
    for j,c,h,_ in validate(v,full):
        index[j]=2*c+h
        z[j]=min(w[j],f32(v[j]['proposed']))
    return w,z,index,b


def score(row,m):
    w,z,idx,b=row
    current=w.copy()
    admitted=seen=0
    for j,key in idx.items():
        seen+=bool(m&(3<<(key//2*2)))
        if m&(1<<key):
            current[j]=z[j]
            admitted+=1
    top=first(current)
    if current[b]==current[top]:
        top=b
    return top,admitted,seen


def exact(rows):
    count=sum(len(row[2]) for row in rows)
    best=None
    valid=0
    for m in range(256):
        n=r=cost=0
        for row in rows:
            j,a,s=score(row,m)
            cost+=max(row[1])-row[1][j]
            n+=a
            r+=s
        if 2*n<=count:
            valid+=1
            candidate=(cost,n,r,m)
            if best is None or candidate<best:
                best=candidate
    return best,valid,count


def verify(main,base,guard,joint,new):
    out=dict(games=0,passes=0,moves=0,cells={})
    for g,n in GAMES.items():
        fits=[z for z in load(main,'fits') if z['game']==g]
        assert len(fits)==8
        train=dict(cpu=sum(r['cpu'] for r in fits),wall=sum(r['clock'] for r in fits))
        charge,delta,diag=Counter(),Counter(),Counter()
        prior_games,fresh=set(),set()
        blocks=[]
        whole={a:[] for a in MODES}
        policies=[]
        for s in SEEDS:
            tag=f'{g}-{s}'
            origin=json.loads((base/(tag+'-fit.json')).read_text())
            added=json.loads((new/(tag+'-cost.json')).read_text())
            for k in ('cpu','wall'):
                assert added[k]>0
                delta[k]+=added[k]/NS
                charge[k]+=(origin[k]+added[k])/NS
            gate=json.loads((new/(tag+'-gate.json')).read_text())
            train_rows=[data(v,False) for _,v in origin['examples']]
            (loss,a,r,m),valid,count=exact(train_rows)
            opt=added['training']
            assert (a,r,m,valid,count)==tuple(opt[k] for k in ('admitted','inspected','mask','feasible','eligible'))
            assert abs(loss-opt['loss'])<1.e-10
            for i in range(8):
                c=gate['coarse'][i//2]
                f=gate['fine'][i]
                mean=gate['all']['sum']/gate['all']['n']
                pc=(c['sum']+4*mean)/(c['n']+4)
                pf=(f['sum']+4*pc)/(f['n']+4)
                assert (pc>mean/2)==bool(m&(3<<(2*(i//2))))
                assert (pc>mean/2 and pf>mean)==bool(m&(1<<i))
            policies.append(opt)
            old=[[] for _ in range(13)]
            for _,v in origin['examples']:
                for i,c,h,_,val in labels(v,False):
                    for k in (0,1+c,5+2*c+h):
                        old[k].append(val)
            oldmask=sum(int(estimate(old,j//2,j%2)[4])<<j for j in range(8))
            seen={tuple(h) for h,_ in origin['examples']}
            for prior in (base,joint):
                seen.update(tuple(r['moves']) for r in load(prior,tag+'-reference'))
                prior_games.update(tuple(r['opening']) for r in load(prior,tag+'-7000'))
            prior_games.update(tuple(r['opening']) for r in load(guard,tag))
            refs=load(new,tag+'-reference')
            assert len(refs)==128
            for rec in refs:
                v=rec['v']
                assert tuple(rec['moves']) not in seen
                row=data(v,True)
                full=[min(map(f32,t['values']),default=f32(t['w'])) for t in v]
                diag['positions']+=1
                diag['eligible']+=len(row[2])
                diag['all_replies']+=sum(t['total'] for t in v)
                for name,mask in [('coupled',m),('earlier',oldmask),('direct',0),('all_nominees',255)]:
                    j,take,inspect=score(row,mask)
                    diag[name+'_regret']+=max(full)-full[j]
                    diag[name+'_proxy']+=max(row[1])-row[1][j]
                    diag[name+'_admitted']+=take
                    diag[name+'_better']+=full[j]>full[row[3]]
                    diag[name+'_worse']+=full[j]<full[row[3]]
                q={a['key']:x for a,x in zip(v,full)}
                fixed={p[0]:q[p[1]] for p in rec['fixed']}
                assert set(fixed)==set(MODES)
                diag['improved']+=fixed['Risk']>fixed['Direct']
                diag['worse']+=fixed['Risk']<fixed['Direct']
                for name,x in fixed.items():
                    diag['fixed_'+name]+=max(full)-x
            games = load(new, tag+'-7000')
            assert len(games) == 36
            blocks.append(games)
            for i in range(6):
                batch = [r for r in games if r['index'] == i]
                assert len(batch) == 6 and {(r['plus'],r['minus']) for r in batch} == SCHEDULE
                assert len({(tuple(r['opening']), r['trace'][0]['signature']) for r in batch}) == 1
                for r in batch:
                    assert (r['n'], r['width'], r['fixed'], r['time'], r['seed']) == (
                        n, 4, 0, 7000000, 15101000+1000*(s-291201))
                    fresh.add(tuple(r['opening']))
                    out['passes'] += check(r)
                    out['games'] += 1
                    out['moves'] += len(r['trace'])
                    for t in r['trace']:
                        arm = r['plus' if t['player'] == 1 else 'minus']
                        validate_tick(t, arm)
                        whole[arm].append(t)
        assert len(fresh) == 48 and fresh.isdisjoint(prior_games)
        comps = {}
        for arm in OPPONENTS:
            entry = compare(blocks, arm, train, charge, arm == 'Direct')
            entry['primary'] = False
            comps['Risk_'+arm] = entry
        out['cells'][g+'_7000'] = dict(calibration=charge, extra=delta, diagnostic=diag,policies=policies,
            modes={a:measure(v) for a, v in whole.items()}, comparisons=comps)
    assert out['games'] == 576
    return out


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(verify(*map(Path, sys.argv[1:])), indent=1, allow_nan=False))
