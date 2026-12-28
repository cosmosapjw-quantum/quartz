"""Separate isolated warnings from shared losses. Never read this oracle online."""
import sys, gzip, json
from collections import Counter
from pathlib import Path
from shadow import f32,recover,estimate,first,validate

def study(d,g):
    s=Counter()
    largest=None
    for seed in range(291201,291209):
        bins=recover(json.loads((d/f'{g}-{seed}-fit.json').read_text()))
        with gzip.open(d/f'{g}-{seed}-reference.jsonl.gz','rt') as f:
            for idx,x in enumerate(map(json.loads,f)):
                v=x['v']
                w=[f32(a['w']) for a in v]
                full=[min(map(f32,a['values']),default=w[i]) for i,a in enumerate(v)]
                k=first(w)
                m=max(y for i,y in enumerate(w) if i!=k)
                challenger=next(i for i,y in enumerate(w) if y==m and i!=k)
                gaps=[a-b for a,b in zip(w,full)]
                assert all(y>=0 for y in gaps)
                advantage=max(full)-full[k]
                span=max(gaps)-min(gaps)
                assert advantage<=span+1e-12
                s['all_equal']+=len(set(full))==1
                s['all_losing']+=max(full)==-1
                s['avoidable_sum']+=advantage
                s['hidden_immediate_losses']+=sum(y==-1 and a>-1 for y,a in zip(full,w))
                s['positions']+=1
                for i,c,z,loss in validate(v,True):
                    if loss<=0:
                        continue
                    a=v[i]
                    *_,admit,est=estimate(bins,c,z)
                    s['count']+=1
                    s['isolated']+=loss
                    useful=advantage>0
                    s['real_opportunity']+=loss*useful
                    s['other_opportunity']+=advantage
                    s['admitted_opportunity']+=advantage*admit
                    s['no_opportunity']+=loss*(not useful)
                    s['no_opportunity_count']+=not useful
                    s['estimated']+=est
                    s['pair_signed']+=full[challenger]-full[k]
                    if largest is None or largest['loss']<loss:
                        largest=dict(seed=seed,index=idx,loss=loss,record=x['moves'],admitted=admit,base=w,
                                    full=full,keys=[a['key'] for a in v],replyrank=a['j']+1,incumbent=k,
                                    runner=challenger,proposed=a['proposed'],fixed=x['fixed'])
    return dict(aggregate=s,largest=largest)


def illustration(w):
    # Independent enumeration of all empty moves in the constructed game.
    from analyze import check
    from rules import _five
    b=[0]*225
    for i,a in enumerate(w['record']):
        assert not b[a]
        b[a]=(-1)**i
        assert not _five(b,a)
    assert len(w['record'])%2==1
    free=[a for a in range(225) if b[a]==0]
    nonlosing=[]
    replies={}
    for a in free:
        b[a]=-1
        if _five(b,a):
            nonlosing.append(a)
        else:
            wins=[]
            for r in free:
                if a!=r:
                    b[r]=1
                    if _five(b,r):
                        wins.append(r)
                    b[r]=0
            if not wins:
                nonlosing.append(a)
            if a in w['keys']:
                replies[a]=wins
        b[a]=0
    return dict(legal=len(free),avoids_loss_in_one=nonlosing,immediate_replies=replies)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    out={g:study(Path(sys.argv[1]),g) for g in ['g15','o8']}
    out['proof']=illustration(out['g15']['largest'])
    print(json.dumps(out,indent=2))
