"""Independent scalar fit and predictive/decision/intervention checks on locked receipts."""
from plan71 import D,T,P,ROOT,read,raw,sha,family
from audit71 import old,features,scalar_basis,distribution,summary,close,POLICIES,DV,decide
from collections import Counter,defaultdict
from fractions import Fraction as F
import json,gzip,math
KINDS=('O70','POOL','COND','CUTG','CUTS')
def cls(d):return 5*(d[0]+2)+d[1]+2
def weight(rows):
    N=Counter((r['source'],r['domain']) for r in rows)
    return [(t,F(1,len(N)*N[r['source'],r['domain']]*len(r['pairs']))) for r in rows for t in r['pairs']]
def stats(p,L,M):
    J=[[x*l for l in r] for x,r in zip(p,L)];K=[[x*l for l in r] for x,r in zip(p,M)]
    q=[sum(r[z] for r in J) for z in range(3)];v=[sum(r[z] for r in K) for z in range(3)]
    Pz=[[r[z]/q[z] for r in J] for z in range(3)];Qz=[[r[z]/v[z] for r in K] for z in range(3)]
    def kl(a,b):return math.fsum(x*math.log(x/y) for x,y in zip(a,b))
    a=math.fsum(kl(x,y) for x,y in zip(J,K));b=kl(q,v);c=math.fsum(w*kl(x,y) for w,x,y in zip(q,Pz,Qz));e=a-b-c
    u=[(d[0]+d[1])/2 for d in DV]
    gg=[math.fsum(x*y for x,y in zip(r,u)) for r in Pz];hh=[math.fsum(x*y for x,y in zip(r,u)) for r in Qz]
    loss=math.fsum(w*(max(0,g)-int(h>0)*g) for w,g,h in zip(q,gg,hh));bound=math.sqrt(max(0,2*c))
    assert abs(e)<1e-12 and loss<=bound+1e-12
    return dict(joint_kl=a,observation_kl=b,posterior_kl=c,chain_residual=e,model_regret=loss,regret_bound=bound)
def main():
    pl=read(D/'PLAN.json');fit=read(T/'FIT.json');doc=read(D/'MODEL.json');md=doc['joint'];lock=read(T/'DEV_LOCK.json')
    assert fit['model_sha256']==sha(D/'MODEL.json') and fit['dev_lock']==sha(T/'DEV_LOCK.json') and doc['historical_data']==sha(P/'DATA.json.gz')
    parent=read(P/'MODEL.json');assert doc['O70']==parent['joint'] and doc['G68']==parent['G68']
    with gzip.open(T/'DATA.json.gz','rt') as f:rows=json.load(f)
    lookup={(r['source'],r['id']):r for r in rows};ex={tuple(v) for v in fit['excluded']};seen=set();ct=Counter();prefix={}
    # Independently enumerate source occupancy, using native receipt for resident controls.
    for panel in ('MAIN','ARCHIVE','NOVEL','TRANSFER'):
        l=read(P/(panel+'_LOCK.json'));assert sha(P/(panel+'_LOCK.json'))==pl['parent_lock_sha256'][panel]
        expected={}
        for m in l['files']:
            f=P/m['file'];assert sha(f)==m['sha256']
            for gs in raw(f):
                for arm in ('MA4','NOBUY','ROB0'):
                    g=gs[arm]
                    for i,r in enumerate(g['rows']):
                        if 'allocation65' not in r:continue
                        s=r['allocation65'];assert r['visits']==4;aa=s['chosen'];bd={m:(l,u) for m,l,u in r['partial']['bounds']}
                        es={m:(n,w,p) for m,n,w,p in s['edges']}
                        eligible=[m for m in s['safe'] if m!=aa and bd[m][0]!=bd[m][1]]
                        if not eligible:continue
                        a0=[m for m in eligible if es[m][0]>0];b0=[m for m in eligible if es[m][0]==0]
                        def val(m):n,w,p=es[m];l,u=bd[m];return (min(u,max(l,w/n)),n,p,-m)
                        ts={}
                        if a0:ts['5']=max(a0,key=val)
                        if b0:ts['6']=max(b0,key=lambda m:(es[m][2],-m))
                        k=(g['seed'],tuple(r['history']),g['color'])
                        expected.setdefault(k,(m['file'],arm,i,g['job']['id'],ts,s,r['partial']['bounds']))
        jobs=[j for j in pl['roots'] if j['domain']==panel];assert len(jobs)==len(expected)
        for j in jobs:
            k=(j['seed'],tuple(j['history']),j['color']);z=expected[k]
            assert z==(j['source_file'],j['source_arm'],j['source_index'],j['family_id'],j['targets'],j['snapshot'],j['bounds'])
        ct['census_roots']+=len(jobs)
    with gzip.open(P/'DATA.json.gz','rt') as f:hist=[r for r in json.load(f) if r['split']=='TRAIN']
    assert len(hist)==547
    for r in hist:
        k=('HIST',r['id']);r['source']='HIST'
        if k not in ex:assert r==lookup[k];seen.add(k)
    for m in lock['files']:
        f=T/m['file'];assert sha(f)==m['sha256']
        for z in raw(f):
            j=z['job'];assert j==pl['roots'][j['id']];key=('NEW',j['id'])
            ys={reg:{int(k):g['score2'] for k,g in v.items()} for reg,v in z['games'].items()}
            cs={reg:{int(k):sum(r['actual_nn'] for r in g['rows'] if r['arm']=='Q') for k,g in v.items()} for reg,v in z['games'].items()}
            ps={}
            for k,r in z['operations'].items():
                o=int(k);a=j['incumbent'];b=j['targets'][k];pre=r['resident70']['prefix'];assert pre['incumbent']==a and dict(pre['targets'])[o]==b
                if key in prefix:assert pre==prefix[key]
                else:prefix[key]=pre
                d=[ys[reg][b]-ys[reg][a] for reg in ('FREE','MA4')];v=r['allocation65']['steps'][-1][1];obs=0 if v< -1/3 else 2 if v>1/3 else 1
                ps[o]=dict(op=o,target=b,d=d,z=obs,x=features(pre,o),cost=r['operation66']['extra_physical'],root_cost=r['actual_nn'],own_delta=[cs[reg][b]-cs[reg][a] for reg in ('FREE','MA4')])
                ct['new_pairs']+=1;ct['diagnostic_physical']+=r['actual_nn'];ct['extra_physical']+=ps[o]['cost'];ct['op'+k]+=1;ct['both_zero']+=d==[0,0];ct['opposite']+=d[0]*d[1]<0
            if key in ex:continue
            r=lookup[key];assert r['family_key']==list(family(j['source_opening'])) and r['board']==list(family(j['history'])) and r['split']==j['split'] and r['domain']==j['domain']
            for t in r['pairs']:close(t,ps[t['op']])
            seen.add(key)
    assert seen==set(lookup) and ct['census_roots']==1307 and ct['new_pairs']==2289 and ct['diagnostic_physical']==lock['counts']['diagnostic_physical'] and ct['extra_physical']==lock['counts']['extra_physical']
    tr=[r for r in rows if r['split']=='TRAIN'];ca=[r for r in rows if r['split']=='CAL'];lt=[r for r in rows if r['split']=='LOCALTEST']
    assert not {tuple(r['family_key']) for r in tr}&{tuple(r['family_key']) for r in ca+lt}
    assert not {tuple(r['board']) for r in tr}&{tuple(r['board']) for r in ca+lt}
    td=weight(tr);n=len(td);assert sum(w for t,w in td)==1
    pr=[F(1,2)]*25;cn={str(o):[[F(1,2)]*3 for _ in DV] for o in (5,6)};mass=Counter();center={str(o):[0.]*33 for o in (5,6)}
    for t,w in td:
        y=cls(t['d']);o=str(t['op']);pr[y]+=w*n;cn[o][y][t['z']]+=w*n;mass[o]+=w
        for i,x in enumerate(t['x']):center[o][i]+=float(w)*x
    close([float(v/(n+F(25,2))) for v in pr],md['prior'])
    for o in cn:
        # Positive weighted counts accumulated n times in float vs exact rationals.
        # Conservative gamma_(n+4) forward-error bound for summation and weight evaluation.
        eps=2**-52;gamma=(n+4)*eps/(1-(n+4)*eps)
        for r,q in zip(cn[o],fit['fit']['channel_weighted_counts'][o]):
            for v,w in zip(r,q):
                assert abs(float(v)-w)<=gamma*float(v), (o,v,w,gamma)
        close([[float(v/sum(r)) for v in r] for r in cn[o]],md['channel'][o]);close([v/float(mass[o]) for v in center[o]],md['center'][o])
    grad=[[.02*x for x in r] for r in md['coef']];cg=[[.02*x for x in r] for r in md['channel_coef']]
    loss=.01*sum(x*x for r in md['coef'] for x in r);closs=.01*sum(x*x for r in md['channel_coef'] for x in r);unit=dict(md,temperature=1.)
    for t,w in td:
        w=float(w);y=cls(t['d']);p,L=distribution(unit,t['x'],t['op'],'COND');z=t['z'];h=scalar_basis(t['x'],md['center'][str(t['op'])],DV[y],'COND')
        loss-=w*math.log(p[y]);closs-=w*math.log(L[y][z])
        for i,pr in enumerate(p):
            for k,x in enumerate(t['x']):grad[i][k]+=w*(pr-int(i==y))*x
        for i,pr in enumerate(L[y]):
            for k,x in enumerate(h):cg[i][k]+=w*(pr-int(i==z))*x
    norms=[math.sqrt(sum(x*x for r in a for x in r)) for a in (grad,cg)]
    assert max(norms)<1.1e-9
    close(loss,fit['fit']['prior']['objective']);close(closs,fit['fit']['channel']['objective'])
    for temp,ref in fit['fit']['temperature_grid']:
        model=dict(md,temperature=temp);v=-sum(float(w)*math.log(old.distribution(model,t['x'],t['op'])[0][cls(t['d'])]) for t,w in weight(ca));close(v,ref)
    assert md['temperature']==min(fit['fit']['temperature_grid'],key=lambda t:(t[1],abs(t[0]-1),t[0]))[0]
    groups={};comparisons={};checks=0
    for sp,rr in [('TRAIN',tr),('CAL',ca),('LOCALTEST',lt)]:
        for dom in ('ALL','MAIN','ARCHIVE','NOVEL','TRANSFER'):
            rs=[r for r in rr if dom=='ALL' or r['domain']==dom]
            if not rs:continue
            k=sp+':'+dom;out={v:Counter() for v in KINDS};counts={v:Counter() for v in KINDS};cuts={v:Counter() for v in ('POOL','CUTG','CUTS')};cc={v:Counter() for v in cuts}
            for t,w in weight(rs):
                w=float(w);x=t['x'];op=t['op'];y=cls(t['d']);z=t['z'];d=t['d'];S={};LS={}
                for v in KINDS:
                    p,L=old.distribution(doc['O70'],x,op) if v=='O70' else distribution(md,x,op,v)
                    s=summary(p,L);S[v]=s;LS[v]=(p,L);g=s['g'];gz=s['gz'][z];post=s['post'][z];a=out[v];c=counts[v]
                    a['conditional_nll']-=w*math.log(L[y][z]);a['z_nll']-=w*math.log(s['q'][z]);a['prior_nll']-=w*math.log(p[y]);a['post_nll']-=w*math.log(post[y])
                    a['prior_brier']+=w*sum((a-int(i==y))**2 for i,a in enumerate(p));a['post_brier']+=w*sum((a-int(i==y))**2 for i,a in enumerate(post))
                    for nm in ('mi','evsi','fish','smooth','coinfo','fisher_kl','rob_evsi'):a[nm]+=w*s[nm]
                    a['always_pair_net']+=w*((int(gz>0)-int(g>0))*sum(d)/4-t['cost']/500)
                    c['pairs']+=1;c['op'+str(op)]+=1;c['both_zero']+=d==[0,0];c['opposite']+=d[0]*d[1]<0;c['prior_switch']+=g>0;c['post_switch']+=gz>0;c['changed']+=(g>0)!=(gz>0);c['evsi_positive_price']+=s['evsi']>.002;c['zero_evsi']+=s['evsi']<1e-14
                p,L=LS['COND'];s=S['COND']
                for v in cuts:
                    p0,M=LS[v];close(p,p0);q=S[v];a=cuts[v];c=cc[v];u=stats(p,L,M);checks+=1
                    for nm,val in u.items():a[nm]+=w*val
                    c['pairs']+=1;c['post_action_disagrees']+=(s['gz'][z]>0)!=(q['gz'][z]>0)
                    a['actual_conditional_nll_delta']+=w*math.log(L[y][z]/M[y][z]);a['actual_posterior_nll_delta']+=w*math.log(s['post'][z][y]/q['post'][z][y]);a['realized_pair_action_gain']+=w*(int(s['gz'][z]>0)-int(q['gz'][z]>0))*sum(d)/4
            for v in KINDS:
                close(dict(out[v]),fit['metrics'][k][v]['point']);assert dict(counts[v])==fit['metrics'][k][v]['counts']
            for v in cuts:
                close(dict(cuts[v]),fit['cuts'][k][v]['point']);assert dict(cc[v])==fit['cuts'][k][v]['counts']
            # Independently evaluate policy readout on exact recorded target outcomes.
            N=Counter((r['source'],r['domain']) for r in rs);vals={v:Counter() for v in POLICIES};cs={v:Counter() for v in POLICIES};contr=defaultdict(Counter)
            for r in rs:
                w=F(1,len(N)*N[r['source'],r['domain']]);ps={t['op']:t for t in r['pairs']};act={}
                for v in POLICIES:
                    model=doc['O70'] if v=='O70' else md;kind='POOL' if v=='POOL' else v if v in ('CUTG','CUTS') else 'COND';rob=v in ('ROB0','ROB');key='rob' if rob else 'g'
                    S={op:summary(*(old.distribution(model,t['x'],op) if v=='O70' else distribution(model,t['x'],op,kind))) for op,t in ps.items()}
                    best,_,B=max([(0,-1,0.)]+[(op,t['target'],S[op][key]) for op,t in ps.items()],key=lambda z:(z[2],z[0]==0,-z[1]))
                    net={op:(s['rob_post_value'] if rob else s['post_value'])-B-.002 for op,s in S.items()}
                    buy=0 if v in ('NOBUY','ROB0') else max([0,*net],key=lambda op:(net.get(op,0.),-op))
                    chosen=best if not buy else buy if S[buy]['rz' if rob else 'gz'][ps[buy]['z']]>0 else 0
                    if r['source']=='NEW':
                        pre=prefix[('NEW',r['id'])];dec=decide(pre,doc,v);assert dec['op']==buy and dec['nobuy']==(ps[best]['target'] if best else pre['incumbent'])
                    d=ps[chosen]['d'] if chosen else [0,0];dn=ps[best]['d'] if best else [0,0];own=ps[chosen]['own_delta'] if chosen else [0,0];cost=ps[buy]['cost'] if buy else 0
                    a=vals[v];c=cs[v];c['roots']+=1;c['buy']+=buy!=0;c['switch']+=chosen!=0;c['physical']+=cost;c['changed_vs_nobuy']+=chosen!=best;c['help']+=sum(d)>sum(dn);c['harm']+=sum(d)<sum(dn);c['free_expand']+=chosen==6 and buy==0;c['free_focus']+=chosen==5 and buy==0
                    for i,rho in enumerate(('FREE','MA4')):a['gain_'+rho]+=w*F(d[i],2);a['whole_utility_'+rho]+=w*(F(d[i],2)-F(own[i]+cost,500))
                    a['root_utility']+=w*(F(sum(d),4)-F(cost,500));a['incremental_vs_nobuy']+=w*(F(sum(d)-sum(dn),4)-F(cost,500));a['predicted_net']+=float(w)*net.get(buy,0.)
                    act[v]=(buy,chosen,d,cost)
                for v,b in [('COND','POOL'),('COND','NOBUY'),('COND','CUTG'),('COND','CUTS'),('ROB','ROB0'),('NOBUY','O70')]:
                    a0,b0=act[v],act[b];c=contr[v+'-'+b];c['roots']+=1;c['different_buy']+=a0[0]!=b0[0];c['different_action']+=a0[1]!=b0[1];c['better']+=sum(a0[2])>sum(b0[2]);c['worse']+=sum(a0[2])<sum(b0[2]);c['cost_delta']+=a0[3]-b0[3];c['root_utility_delta']+=w*(F(sum(a0[2])-sum(b0[2]),4)-F(a0[3]-b0[3],500))
            for v in POLICIES:
                assert dict(cs[v])==fit['local'][k][v]['counts']
                close({n:float(v0) for n,v0 in vals[v].items()},fit['local'][k][v]['point'])
            groups[k]=dict(roots=len(rs),pairs=sum(len(r['pairs']) for r in rs));comparisons[k]={v:{n:float(x) if isinstance(x,F) else x for n,x in c.items()} for v,c in contr.items()}
    fresh={family(j['opening']) for j in pl['jobs']};assert len(fresh)==60
    for l in pl['prior_locks']:
        f=ROOT/l['path'];assert sha(f)==l['sha256']
        prior={family(j['opening']) for j in read(f).get('jobs',[]) if isinstance(j.get('opening'),list) and len(j['opening'])==4 and all(type(x)==int and 0<=x<49 for x in j['opening'])}
        assert not prior&fresh
    result=dict(counts=dict(ct),excluded=len(ex),gradient_norms=norms,objectives=[loss,closs],metrics_groups=groups,partition_checks=checks,local_contrasts=comparisons,opening_families=len(fresh),prior_locks=len(pl['prior_locks']),model_sha256=sha(D/'MODEL.json'))
    (T/'INDEPENDENT.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print({k:v for k,v in result.items() if k!='local_contrasts'},flush=True)
    for k in ('CAL:ALL','LOCALTEST:ALL'):print(k,comparisons[k],flush=True)
if __name__=='__main__':main()
