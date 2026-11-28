"""Independent scalar fit, heldout local actual continuation analysis, D4 native geometry."""
from plan69 import D,T,P,ROOT,read,raw,sha,family
from audit69 import check_observation,coordinate_counts,old
from evidence69 import counts
from collections import Counter,defaultdict
import math,json,gzip
CLASSES=(-2,-1,1,2)
def main():
    p=read(D/'PLAN.json');models=read(D/'MODELS.json');fit=read(T/'FIT.json');lock=read(T/'DEV_LOCK.json');hist=read(P/'DEV_LOCK.json')
    assert fit['models_sha256']==sha(D/'MODELS.json') and fit['dev_lock']==sha(T/'DEV_LOCK.json') and fit['historical_atlas']==sha(T/'HIST_ATLAS.json.gz')
    assert models['G68']==read(P/'MODELS.json')['GEOM']
    with gzip.open(T/'DATA.json.gz','rt') as f:rows=json.load(f)
    with gzip.open(T/'HIST_ATLAS.json.gz','rt') as f:atlas={r['id']:r for r in json.load(f)}
    lookup={(r['source'],r['id'],r['regime']):r for r in rows};assert len(lookup)==len(rows)
    excluded={tuple(x) for x in fit['excluded']};checked=set();sens=Counter();ct=Counter();local=defaultdict(Counter)
    def transform(m,t):
        r,c=divmod(m,7)
        if t>=4:c=6-c
        for _ in range(t%4):r,c=c,6-r
        return r*7+c
    def soft(h,x,t):
        z=[(o+sum(c*f for c,f in zip(w,x)))/t for o,w in zip(h['offset'],h['coef'])]
        e=[math.exp(v-max(z)) for v in z];return [v/sum(e) for v in e]
    def pred(md,x):
        r=soft(md['nonzero'],x,md['nonzero']['temperature'])[1];q=soft(md['conditional'],x,md['conditional']['temperature'])
        return r,q,r*((q[3]-q[0])+(q[2]-q[1])/2)
    def inspect(source,j,fs,labels):
        key=(source,j['id'])
        if key in excluded:
            assert all((*key,reg) not in lookup for reg in labels);return
        u,v=labels['FREE'],labels['MA4']
        sp=lookup[(*key,'FREE')]['split']
        sens[sp,'roots']+=1;sens[sp,'different']+=u!=v;sens[sp,'opposite']+=u*v<0;sens[sp,'one_tie']+=(u==0)!=(v==0)
        for reg,y in labels.items():
            k=(*key,reg);z=lookup[k];assert z['y']==y and z['family']==list(family(j['source_opening'])) and z['board']==list(family(j['history']))
            assert z['source']==source and z['domain']==j['domain'] and (sp=='TRAIN' if source=='HIST' else sp==j['split'])
            for x,v in fs.items():assert max(abs(a-b) for a,b in zip(v,z['features'][x]))<1e-12
            checked.add(k)
    for meta in hist['files']:
        f=P/meta['file'];assert sha(f)==meta['sha256']
        for z in raw(f):
            j=z['job'];r=z['games']['FREE']['MA4']['rows'][0];v=atlas[j['id']]
            fs,cost=check_observation(r,dict(a=r['allocation65']['chosen'],b=r['allocation65']['fallback'],counts=v['counts'],features=v['features']),'GEOM',True)
            assert cost==0;ct['historical_candidates']+=len(v['counts']);ct['historical_roots']+=1
            labels={reg:gs['VOTE']['score2']-gs['MA4']['score2'] for reg,gs in z['games'].items()}
            assert v['labels']==labels
            inspect('HIST',j,fs,labels)
    for meta in lock['files']:
        f=T/meta['file'];assert sha(f)==meta['sha256']
        for z in raw(f):
            j=z['job'];assert j==p['roots'][j['id']]
            r=z['games']['FREE']['MA4']['rows'][0];obs=z['observation'];fs,cost=check_observation(r,obs,'GEOM',True);assert cost==0
            ct['new_candidates']+=len(obs['counts']);ct['new_roots']+=1
            if j['id']%13==0:
                for t in range(8):
                    h=[transform(m,t) for m in r['history']]
                    ms=[transform(int(m),t) for m in obs['counts']]
                    assert counts(h,ms)=={str(transform(int(m),t)):v for m,v in obs['counts'].items()}
                    ct['d4_candidate_checks']+=len(ms)
            labels={reg:gs['VOTE']['score2']-gs['MA4']['score2'] for reg,gs in z['games'].items()}
            inspect('NEW',j,fs,labels)
            if ('NEW',j['id']) in excluded:continue
            for reg,gs in z['games'].items():
                y=labels[reg];n={k:sum(r['actual_nn'] for r in g['rows'] if r['arm']=='Q') for k,g in gs.items()}
                decisions={k:pred(models[k],fs['GEOM' if k=='G68' else k])[2]>0 for k in ('OLD','CAP','GEOM','G68')}
                for k,sw in decisions.items():
                    c=local[j['split'],j['domain'],reg,k]
                    c['roots']+=1;c['switch']+=sw;c['help']+=sw and y>0;c['harm']+=sw and y<0;c['tie']+=sw and y==0
                    c['gain2']+=y*sw;c['own_nn_delta']+=sw*(n['VOTE']-n['MA4']);c['oracle2']+=max(y,0);c['always2']+=y
                for k in ('OLD','CAP','G68'):
                    c=local[j['split'],j['domain'],reg,'GEOM-'+k];delta=int(decisions['GEOM'])-int(decisions[k]);d2=delta*y
                    c['roots']+=1;c['different']+=delta!=0;c['better']+=d2>0;c['worse']+=d2<0;c['gain2']+=d2;c['own_nn_delta']+=delta*(n['VOTE']-n['MA4'])
    assert checked==set(lookup) and ct['new_candidates']==lock['counts']['geometry_candidates'] and ct['historical_roots']==789 and ct['new_roots']==547
    assert {':'.join(k):v for k,v in sens.items()}==fit['sensitivity']
    tr=[r for r in rows if r['split']=='TRAIN'];ca=[r for r in rows if r['split']=='CAL'];lt=[r for r in rows if r['split']=='LOCALTEST']
    assert not {tuple(r['family']) for r in tr}&{tuple(r['family']) for r in ca+lt}
    assert not {tuple(r['board']) for r in tr}&{tuple(r['board']) for r in ca+lt}
    def weighted(rr):
        n=Counter((r['source'],r['domain']) for r in rr)
        return [(r,1/(len(n)*n[r['source'],r['domain']])) for r in rr]
    def hd(rr,head):
        d=[(r,w) for r,w in weighted(rr) if head=='nonzero' or r['y']!=0];s=sum(w for r,w in d)
        return [(r,w/s,int(r['y']!=0) if head=='nonzero' else CLASSES.index(r['y'])) for r,w in d]
    heads={}
    for k in ('OLD','CAP','GEOM'):
        for name in ('nonzero','conditional'):
            h=models[k][name];z=fit['heads'][k][name];td=hd(tr,name);cd=hd(ca,name)
            m=len(h['coef']);prior=[.5]*m
            for r,w,y in td:prior[y]+=w*len(td)
            assert max(abs(v/(len(td)+.5*m)-u) for v,u in zip(prior,h['prior']))<1e-12
            grad=[[.02*c for c in w] for w in h['coef']];loss=.01*sum(c*c for w in h['coef'] for c in w)
            for r,w,y in td:
                x=r['features'][k];pr=soft(h,x,1.);loss-=w*math.log(pr[y])
                for i in range(m):
                    for j,v in enumerate(x):grad[i][j]+=w*(pr[i]-int(i==y))*v
            norm=math.sqrt(sum(v*v for row in grad for v in row));assert norm<1.1e-9 and abs(loss-z['objective'])<1e-12
            grid=[]
            for t,nll in z['grid']:
                v=-sum(w*math.log(soft(h,r['features'][k],t)[y]) for r,w,y in cd);assert abs(v-nll)<1e-12
                grid.append((t,v))
            assert min(grid,key=lambda q:(q[1],abs(q[0]-1),q[0]))[0]==h['temperature']
            heads[k+':'+name]=dict(norm=norm,loss=loss,temperature=h['temperature'])
    for key,z in fit['metrics'].items():
        sp,dom,reg,k=key.split(':');rr=[r for r in rows if r['split']==sp and (dom=='ALL' or dom==r['domain']) and (reg=='ALL' or reg==r['regime'])]
        u=Counter();n=Counter();md=models[k]
        for r,w in weighted(rr):
            x=r['features']['OLD' if k=='CONST' else 'GEOM' if k=='G68' else k];v,q,g=pred(md,x)
            pp=[v*q[0],v*q[1],1-v,v*q[2],v*q[3]];y=r['y'];sw=g>0
            u['nll']-=w*math.log(pp[y+2]);u['brier']+=w*sum((x-int(i==y+2))**2 for i,x in enumerate(pp));u['gain']+=w*sw*y/2;u['switch_fraction']+=w*sw
            n['switch_count']+=sw
        for k0,v in u.items():assert abs(v-z[k0])<1e-12,(key,k0,v,z[k0])
        assert n['switch_count']==z['switch_count']
    new={family(j['opening']) for j in p['jobs']};assert len(new)==60
    for l in p['prior_locks']:
        f=ROOT/l['path'];assert sha(f)==l['sha256']
        oldfs={family(j['opening']) for j in read(f).get('jobs',[]) if isinstance(j.get('opening'),list) and len(j['opening'])==4 and all(type(a)==int and 0<=a<49 for a in j['opening'])}
        assert not oldfs&new
    localout={':'.join(k):dict(counts=dict(c),gain=c['gain2']/(2*c['roots']),utility=(c['gain2']/2-c['own_nn_delta']/500)/c['roots']) for k,c in local.items()}
    out=dict(checked_labels=len(checked),excluded=len(excluded),counts=dict(ct),heads=heads,metrics_checked=len(fit['metrics']),opening_families=len(new),prior_locks=len(p['prior_locks']),sensitivity=fit['sensitivity'],local=localout,model_sha256=sha(D/'MODELS.json'))
    (T/'INDEPENDENT.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print({k:v for k,v in out.items() if k!='local'},flush=True)
    for k,v in sorted(localout.items()):
        if k.startswith(('CAL:NOVEL:','LOCALTEST:TRANSFER:')):print(k,v,flush=True)
if __name__=='__main__':main()
