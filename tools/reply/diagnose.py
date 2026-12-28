"""Why a local risk estimate may fail. No tuned predictor is returned to the games."""
from collections import Counter
from pathlib import Path
from statistics import mean
import gzip,json,sys
from shadow import f32,first,validate,recover,estimate


def diagnostic(d,g):
    hist=Counter()
    strata={s:[] for s in ['admitted','rejected','all']}
    records=[]
    for seed in range(291201,291209):
        bins=recover(json.loads((d/f'{g}-{seed}-fit.json').read_text()))
        with gzip.open(d/f'{g}-{seed}-reference.jsonl.gz','rt') as f:
            for x in map(json.loads,f):
                v=x['v']
                w=[f32(a['w']) for a in v]
                k=first(w)
                full=[min(map(f32,a['values']),default=w[i]) for i,a in enumerate(v)]
                m=max(a for i,a in enumerate(w) if i!=k)
                h=first(full)
                j=next(i for i,a in enumerate(w) if a==m and i!=k)
                shift=(w[k]-full[k])-(w[j]-full[j])-(w[k]-w[j])
                assert abs(shift-(full[j]-full[k]))<1.e-10
                hist['strict_reversal']+=full[h]>full[k]
                hist['tied_start']+=m==w[k]
                hist['rival_becomes_worse']+=full[j]<full[k] and full[k]<m
                hist['harmful_omission']+=full[k]<m
                hist['joint_reduction']+=full[k]<w[k] and full[j]<w[j]
                hist['incumbent_access']+=v[k]['total']>4
                hist['local_5']+=v[k]['total']>4 and f32(v[k]['values'][4])<m
                hist['local_5_12']+=any(f32(u)<m for u in v[k]['values'][4:12])
                fixed={t[0]:t[1] for t in x['fixed']}
                selected={a['key']:i for i,a in enumerate(v)}
                change=fixed['Risk']!=fixed['Direct']
                actual=full[selected[fixed['Risk']]]-full[selected[fixed['Direct']]]
                hist['fixed_any']+=change
                triggered=False
                flip=False
                for i,c,other,loss in validate(v,True):
                    p,p1,p2,screen,admit,gain=estimate(bins,c,other)
                    if admit:
                        triggered=True
                    if loss>0:
                        hist['any_candidate']+=1
                        hist['incumbent_tied_when_crossed']+=w[k]==m
                        if admit:
                            flip=True
                            hist['conditional_rival_loss']+=full[j]<full[k]
                            hist['conditional_rival_gain']+=full[j]>full[k]
                            if len(records)<5:
                                records.append(dict(seed=seed,moves=x['moves'],values=w,incumbent=k,runner=j,full=full,
                                                proposed=v[i]['proposed'],rank=v[i]['j']+1,prob=p2,impact=gain))
                    for bucket in ['all','admitted' if admit else 'rejected']:
                        strata[bucket].append((p2 if screen else p1,float(loss>0),loss))
                hist['positions_with_gate']+=triggered
                hist['fixed_changed_with_cross']+=change and flip
                hist['fixed_changed_no_cross']+=change and not flip
                hist['fixed_regret_improved']+=actual>0
                hist['fixed_regret_worse']+=actual<0
                hist['fixed_equivalent']+=change and actual==0
    return dict(counts=hist,groups={k:[len(v),*[mean(x) for x in zip(*v)]] for k,v in strata.items()},examples=records)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Do not disable assertions')
    print(json.dumps({g:diagnostic(Path(sys.argv[1]),g) for g in ['g15','o8']},indent=2))
