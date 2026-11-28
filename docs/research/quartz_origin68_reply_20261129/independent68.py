"""Independent scalar fit, label, D4 geometry and probability diagnostics from actual receipts."""
from plan68 import D,T,P,ROOT,read,raw,sha,family
from audit68 import check_observation,coordinate_candidate
from collections import Counter,defaultdict
import math,json,gzip
CLASSES=(-2,-1,1,2)
def main():
    p=read(D/'PLAN.json');models=read(D/'MODELS.json');fit=read(T/'FIT.json');lock=read(T/'DEV_LOCK.json')
    assert fit['models_sha256']==sha(D/'MODELS.json') and fit['dev_lock']==sha(T/'DEV_LOCK.json')
    with gzip.open(T/'DATA.json.gz','rt') as f:rows=json.load(f)
    lookup={(r['id'],r['regime']):r for r in rows};assert len(lookup)==len(rows)
    excluded=set(fit['excluded']);checked=set();d4=0;sens=Counter();ct=Counter()
    def transform(m,t):
        r,c=divmod(m,7)
        if t>=4:c=6-c
        for _ in range(t%4):r,c=c,6-r
        return r*7+c
    def transform_pattern(z,t):
        return dict(wins=sorted(transform(m,t) for m in z['wins']),pairs=sorted(sorted(transform(m,t) for m in v) for v in z['pairs']),forks=sorted(transform(m,t) for m in z['forks']))
    for meta in lock['files']:
        f=T/meta['file'];assert sha(f)==meta['sha256']
        for z in raw(f):
            j=z['job'];assert j==p['roots'][j['id']]
            r=z['games']['FREE']['MA4']['rows'][0];obs=z['observation'];fs,cost=check_observation(r,obs,'REPLY')
            ct['probe_nn']+=cost
            if j['id']%7==0:
                for g in obs['geometry']:
                    for t in range(8):
                        a0,_=coordinate_candidate([transform(m,t) for m in r['history']],transform(g['move'],t))
                        assert a0['own']==transform_pattern(g['own'],t) and a0['opp']==transform_pattern(g['opp'],t)
                        assert a0['reply_count']==g['reply_count'] and a0['legal_count']==g['legal_count'];d4+=1
            labels={}
            for reg,gs in z['games'].items():
                y=gs['VOTE']['score2']-gs['MA4']['score2'];labels[reg]=y
                k=(j['id'],reg)
                if j['id'] in excluded:assert k not in lookup;continue
                a0=lookup[k];assert y==a0['y'] and a0['family']==list(family(j['source_opening'])) and a0['board']==list(family(j['history']))
                assert a0['source']==j['source'] and a0['domain']==j['domain'] and a0['split']==j['split']
                for x,v in fs.items():assert max(abs(a-b) for a,b in zip(v,a0['features'][x]))<1e-12
                checked.add(k)
            if j['id'] not in excluded:
                u,v=labels['FREE'],labels['MA4'];sp=j['split'];sens[sp,'roots']+=1;sens[sp,'different']+=u!=v;sens[sp,'opposite']+=u*v<0;sens[sp,'one_tie']+=(u==0)!=(v==0)
    assert checked==set(lookup) and ct['probe_nn']==lock['counts']['diagnostic_probe_nn']
    assert {':'.join(k):v for k,v in sens.items()}==fit['sensitivity']
    tr=[r for r in rows if r['split']=='TRAIN'];ca=[r for r in rows if r['split']=='CAL']
    assert not {tuple(r['family']) for r in tr}&{tuple(r['family']) for r in ca}
    assert not {tuple(r['board']) for r in tr}&{tuple(r['board']) for r in ca}
    def weighted(rr):
        count=Counter((r['source'],r['domain']) for r in rr)
        return [(r,1/(len(count)*count[r['source'],r['domain']])) for r in rr]
    def soft(h,x,t):
        z=[(o+sum(c*f for c,f in zip(w,x)))/t for o,w in zip(h['offset'],h['coef'])]
        e=[math.exp(v-max(z)) for v in z];return [v/sum(e) for v in e]
    def head_data(rr,head):
        data=[(r,w) for r,w in weighted(rr) if head=='nonzero' or r['y']!=0];tot=sum(w for r,w in data)
        return [(r,w/tot,int(r['y']!=0) if head=='nonzero' else CLASSES.index(r['y'])) for r,w in data]
    heads={}
    for k in ('OLD','GEOM','REPLY'):
        for name in ('nonzero','conditional'):
            h=models[k][name];z=fit['heads'][k][name];td=head_data(tr,name);cd=head_data(ca,name)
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
    metrics={}
    for key,z in fit['metrics'].items():
        sp,dom,reg,k=key.split(':');rr=[r for r in rows if r['split']==sp and (dom=='ALL' or dom==r['domain']) and (reg=='ALL' or reg==r['regime'])]
        u=Counter();n=Counter();md=models[k]
        for r,w in weighted(rr):
            x=r['features']['OLD' if k=='CONST' else k];v=soft(md['nonzero'],x,md['nonzero']['temperature'])[1];q=soft(md['conditional'],x,md['conditional']['temperature'])
            pp=[v*q[0],v*q[1],1-v,v*q[2],v*q[3]];g=v*((q[3]-q[0])+(q[2]-q[1])/2);y=r['y'];sw=g>0
            u['nll']-=w*math.log(pp[y+2]);u['brier']+=w*sum((x-int(i==y+2))**2 for i,x in enumerate(pp));u['gain']+=w*sw*y/2;u['switch_fraction']+=w*sw
            n['switch_count']+=sw
        for k0,v in u.items():assert abs(v-z[k0])<1e-12,(key,k0,v,z[k0])
        assert n['switch_count']==z['switch_count']
    new={family(j['opening']) for j in p['jobs']};assert len(new)==60
    for l in p['prior_locks']:
        f=ROOT/l['path'];assert sha(f)==l['sha256']
        old={family(j['opening']) for j in read(f).get('jobs',[]) if isinstance(j.get('opening'),list) and len(j['opening'])==4 and all(type(x)==int and 0<=x<49 for x in j['opening'])}
        assert not old&new
    out=dict(checked_labels=len(checked),roots=len(checked)//2,excluded=len(excluded),d4_checks=d4,probe_nn=ct['probe_nn'],heads=heads,metrics_checked=len(fit['metrics']),opening_families=len(new),prior_locks=len(p['prior_locks']),sensitivity=fit['sensitivity'],model_sha256=sha(D/'MODELS.json'))
    (T/'INDEPENDENT.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(out,flush=True)
if __name__=='__main__':main()
