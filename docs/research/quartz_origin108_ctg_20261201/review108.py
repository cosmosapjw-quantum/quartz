"""Independent standard-library arithmetic review; no runtime/fit import."""
from paths108 import *
import subprocess, gzip, math, statistics as st, collections as C
def rows(z):
    assert sha(z['file'])==z['sha256']
    with gzip.open(z['file'],'rt') as f:return [json.loads(l) for l in f]
def recount(g,actor):
    own=sum(r['calls'] for r in g['rows'] if r['side']==actor)
    opp=sum(r['calls'] for r in g['rows'] if r['side']!=actor)
    assert (own,opp)==(g['own'],g['opponent'])
    assert g['terminal'] and not g['censor']
    return own,opp
def main():
    for n in ('SOURCE108.json','ARENA_FREEZE108.json'):
        for f,h in read(D/n)['files'].items():assert sha(f)==h,f
    for k,h in read(D/'SOURCE108.json')['original_blobs'].items():
        assert hashlib.sha256(subprocess.check_output(['git','show',k],cwd=ROOT)).hexdigest()==h
    changed=subprocess.check_output(['git','diff','--name-only',BASE,'HEAD'],cwd=ROOT,text=True).splitlines()
    assert all(f.startswith(str(D.relative_to(ROOT))+'/') for f in changed)
    model=read(D/'MODELS108.json');res=read(D/'C07_RESULTS108.json')
    dv=C.Counter();av=C.Counter();out={};shards=0
    for lane in ('rapfi','go9','hex7_mohex'):
        dd=C.Counter();labs=[]
        for q in rows(read(D/f'DEVLOCK108_{lane}.json')):
            dd['families']+=1;dd['scan_queries']+=len(q['scan']);dd['scan_calls']+=sum(z['calls'] for z in q['scan'])
            if not q['selected']:continue
            dd['selected']+=1;dd['exposed']+=int(q['exposed'])
            a,b=q['seq'],q['skip'];dd['paired_queries']+=1;dd['paired_calls']+=b['calls']
            for g in q['tails'].values():
                own,opp=recount(g,q['actor']);dd.update(tail_runs=1,tail_moves=len(g['rows']),tail_own_calls=own,tail_opponent_calls=opp)
            x,y=q['tails'][str(a['move'])],q['tails'][str(b['move'])]
            same=a['move']==b['move'];assert len(q['tails'])==(1 if same else 2) and q['suffix_reused']==same
            dd['reused']+=int(same);dd['changed']+=int(not same);dd['complete']+=1
            lab=(y['Y']-x['Y'],b['calls']-a['calls'],y['own']-x['own'])
            labs.append(lab)
        assert dict(dd)==read(D/f'DEVLOCK108_{lane}.json')['counts'],(lane,dd)
        dv.update(dd);shards+=1
        data={};aa=C.Counter();skipcount=0
        lock=read(D/f'ARENALOCK108_{lane}.json')
        for f in lock['files']:
            shards+=1
            for g in rows(f):
                actor=g['actor'];own,opp=recount(g,actor)
                key=g['job']['id'],g['arm'],actor
                assert key not in data;data[key]=g
                aa.update(games=1,moves=len(g['rows']),calls=own+opp,terminal=1,censored=0)
                for z in g['rows']:
                    req=z['request'];assert req['history' if lane=='rapfi' else 'h']==z['history']
                    if g['arm']!='CTG' or z['side']!=actor:continue
                    if lane=='hex7_mohex':
                        cfg=model[lane]['config'];assert cfg==dict(mode='progress',risk='diag',shrink=8)
                        p=z['context']['progress'];rr=[r for r in model[lane]['rows'] if r['progress']==p]
                        assert len(set(r['family'] for r in rr))==len(rr)
                        atoms=[(r['Y'],-.01*r['local'],-.01*r['tail']) for r in rr]+[(0,0,0)]*8
                        N=len(atoms);mu=[st.mean(v[i] for v in atoms) for i in range(3)]
                        v=sum(st.mean((a[i]-mu[i])**2 for a in atoms) for i in range(3))
                        take=len(rr)>=2 and sum(mu)-.5*math.sqrt(v/(N+1))>1e-12
                    else:assert model[lane]['config'] is None;take=False
                    assert z['chosen']==('SKIP' if take else 'SEQ'),(lane,z['chosen'],take)
                    skipcount+=int(take)
        assert dict(aa)==lock['counts'];av.update(aa)
        stats={}
        for ref in ('SEQ','SKIP'):
            fs=C.defaultdict(list);cs=[];ys=[];same=0
            for (i,arm,c),g in data.items():
                if arm!='CTG':continue
                b=data[i,ref,c];dc=g['own']-b['own'];dy=g['Y']-b['Y'];cs.append(dc);ys.append(dy)
                fs[i].append(dy-model[lane]['price']*dc);same+=g['history']==b['history']
            means={i:st.mean(v) for i,v in fs.items()}
            assert all(len(v)==2 for v in fs.values())
            stats[ref]=dict(call_differences=cs,payoff_differences=ys,same_history=same,mean_net=st.mean(means.values()),family_mean=means,leave_one_family_out={i:st.mean(x for j,x in means.items() if j!=i) for i in means})
        assert sum(stats['SEQ']['call_differences'])==res['lanes'][lane]['contrasts']['CTG']['calls_delta']
        assert skipcount==res['lanes'][lane]['arms']['CTG']['actual_skip_decisions']
        out[lane]=dict(dev_labels=len(labs),dev_sums=list(map(sum,zip(*labs))),counts=dict(aa),skip_decisions=skipcount,contrasts=stats)
    assert dict(dv)==res['development'] and dict(av)==res['total']
    assert shards==13 and av['games']==av['terminal']==70 and av['calls']==78523 and av['moves']==1730
    w=read(D/'MATHHARNESS108.json');ids=w['origin108_updates']
    assert len(ids)==len(set(ids))==6 and all(sum(e['id']==i for e in w['evidence'])==1 for i in ids)
    r=dict(status='verified_arithmetic',scope='Separate standard-library recount and selected-policy calculation; native legal replay already performed in audit108.py; not independent researcher or new engine replay.',shards=shards,dev=dict(dv),arena=dict(av),lanes=out,unique_evidence=len(ids))
    write(D/'REVIEW108.json',r);print(json.dumps(r,indent=2))
if __name__=='__main__':main()
