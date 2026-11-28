from plan68 import D,T,read,raw,sha
from collections import Counter
import sys,json
def sem(x):
    if isinstance(x,dict):return {k:sem(v) for k,v in x.items() if not k.endswith('_ns') and k not in ('played','evidence68')}
    if isinstance(x,list):return [sem(v) for v in x]
    return x
def main(mode):
    lock=read(T/(mode+'_LOCK.json'));assert lock['plan']==sha(D/'PLAN.json') and lock['model']==sha(D/'MODELS.json')
    out={}
    for arm,ref in [('OLD','MA4'),('GEOM','OLD'),('REPLY','GEOM'),('GEOM','MA4'),('REPLY','MA4'),('OLD','VOTE'),('GEOM','VOTE'),('REPLY','VOTE')]:
        c=Counter()
        for m in lock['files']:
            f=T/m['file'];assert sha(f)==m['sha256']
            for gs in raw(f):
                a,b=gs[arm],gs[ref];c['episodes']+=1;c['same_history']+=a['history']==b['history'];c['better']+=a['score2']>b['score2'];c['worse']+=a['score2']<b['score2'];c['delta_score2']+=a['score2']-b['score2'];c['delta_both_physical']+=a['actual_nn']-b['actual_nn'];c['probe_nn']+=a['probe_nn']
                for r in a['rows']:
                    if 'evidence68' not in r:continue
                    z=r['evidence68'];c['eligible']+=1;c['discord']+=z['a']!=z['b'];c['switch']+=z['chosen']!=z['a']
                div=False
                for x,y in zip(a['rows'],b['rows']):
                    assert x['history']==y['history'] and sem(x)==sem(y)
                    c['common_roots']+=1;c['common_native_delta']+=x['actual_nn']-y['actual_nn']
                    cost=x.get('evidence68',{}).get('probe_nn',0)-y.get('evidence68',{}).get('probe_nn',0);c['common_probe_delta']+=cost
                    if x['played']!=y['played']:
                        assert x['arm']=='Q';c['first_divergence']+=1;div=True;break
                if not div:assert a['history']==b['history'] and a['score2']==b['score2'] and a['actual_nn']-b['actual_nn']==a['probe_nn']-b['probe_nn']
        assert c['episodes']==(336 if mode=='MAIN' else 72) and c['same_history']+c['first_divergence']==c['episodes'] and c['common_native_delta']==0
        out[arm+'-'+ref]=dict(c)
    z=dict(mode=mode,contrasts=out,lock_sha256=sha(T/(mode+'_LOCK.json')))
    (T/(mode+'_MECHANISM.json')).write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
    print(mode,json.dumps(z),flush=True)
if __name__=='__main__':main(sys.argv[1])
