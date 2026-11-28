"""Independent scalar fit/decision verification, actual joint outcome and observation evidence."""
from plan70 import D,T,P,ROOT,read,raw,sha,family
from audit70 import features,decide,distribution,summary,close,POLICIES,DV
from collections import Counter,defaultdict
from fractions import Fraction as F
import math,json,gzip
def cls(d):return (d[0]+2)*5+d[1]+2
def main():
    pl=read(D/'PLAN.json');doc=read(D/'MODEL.json');md=doc['joint'];fit=read(T/'FIT.json');lk=read(T/'DEV_LOCK.json')
    assert fit['model_sha256']==sha(D/'MODEL.json') and fit['dev_lock']==sha(T/'DEV_LOCK.json') and doc['G68']==read(P/'MODELS.json')['G68']
    with gzip.open(T/'DATA.json.gz','rt') as f:rows=json.load(f)
    byid={r['id']:r for r in rows};excluded=set(fit['excluded']);assert set(byid)|excluded==set(range(930)) and not set(byid)&excluded
    prefixes={};ct=Counter();seen=set()
    # Parent occupancy census identity and no outcomes used in root selection.
    source=Counter()
    for panel in ('MAIN','ARCHIVE','NOVEL','TRANSFER'):
        lock=read(P/(panel+'_LOCK.json'));assert sha(P/(panel+'_LOCK.json'))==pl['parent_lock_sha256'][panel]
        for m in lock['files']:
            f=P/m['file'];assert sha(f)==m['sha256']
            for gs in raw(f):
                g=gs['MA4']
                for i,r in enumerate(g['rows']):
                    if 'allocation65' not in r:continue
                    source[(panel,m['file'],g['job']['id'],g['seed'],g['color'],i,tuple(r['history']))]+=1
    planned=Counter((j['domain'],j['source_file'],j['family_id'],j['seed'],j['color'],j['source_index'],tuple(j['history'])) for j in pl['roots'])
    assert source==planned
    for meta in lk['files']:
        f=T/meta['file'];assert sha(f)==meta['sha256']
        for z in raw(f):
            j=z['job'];i=j['id'];assert j==pl['roots'][i] and i not in seen;seen.add(i)
            assert set(z['operations'])==set(j['targets'])
            ys={reg:{int(m):g['score2'] for m,g in gs.items()} for reg,gs in z['games'].items()}
            cs={reg:{int(m):sum(r['actual_nn'] for r in g['rows'] if r['arm']=='Q') for m,g in gs.items()} for reg,gs in z['games'].items()}
            ps={}
            for op0,r in z['operations'].items():
                op=int(op0);p=r['resident70']['prefix'];m=j['targets'][op0];aa=j['incumbent']
                if i in prefixes:assert prefixes[i]==p
                else:prefixes[i]=p
                d=[ys[reg][m]-ys[reg][aa] for reg in ('FREE','MA4')];x=features(p,op);v=r['allocation65']['steps'][-1][1]
                zz=0 if v< -1/3 else 2 if v>1/3 else 1
                ps[op]=dict(op=op,target=m,d=d,z=zz,x=x,cost=r['operation66']['extra_physical'],root_cost=r['actual_nn'],own_delta=[cs[reg][m]-cs[reg][aa] for reg in ('FREE','MA4')])
                ct['actual_pairs']+=1;ct['actual_diagnostic_physical']+=r['actual_nn'];ct['extra_physical']+=ps[op]['cost'];ct['op'+op0]+=1
                ct['opposite']+=d[0]*d[1]<0;ct['both_zero']+=d==[0,0]
            if i not in byid:continue
            row=byid[i];assert row['split']==j['split'] and row['domain']==j['domain'] and row['family_key']==list(family(j['source_opening'])) and row['board']==list(family(j['history']))
            for t in row['pairs']:close(t,ps[t['op']])
    assert len(seen)==930 and ct['actual_pairs']==1641 and ct['actual_diagnostic_physical']==lk['counts']['diagnostic_physical'] and ct['extra_physical']==lk['counts']['extra_physical']
    # Family and canonical board separation, exact prior lock set.
    tr=[r for r in rows if r['split']=='TRAIN'];ca=[r for r in rows if r['split']=='CAL'];lt=[r for r in rows if r['split']=='LOCALTEST']
    assert not {tuple(r['family_key']) for r in tr}&{tuple(r['family_key']) for r in ca+lt}
    assert not {tuple(r['board']) for r in tr}&{tuple(r['board']) for r in ca+lt}
    def weights(rr):
        N=Counter(r['domain'] for r in rr)
        return [(t,F(1,len(N)*N[r['domain']]*len(r['pairs']))) for r in rr for t in r['pairs']]
    td=weights(tr);cd=weights(ca);n=len(td);assert sum(w for t,w in td)==1
    prior=[F(1,2)]*25;cnt={str(o):[[F(1,2)]*3 for _ in range(25)] for o in (5,6)};opprior={str(o):[F(1,2)]*25 for o in (5,6)}
    for t,w in td:
        y=cls(t['d']);prior[y]+=w*n;cnt[str(t['op'])][y][t['z']]+=w*n;opprior[str(t['op'])][y]+=w*n
    close([float(v/(n+F(25,2))) for v in prior],md['prior'])
    for o in cnt:
        close([[float(v) for v in row] for row in cnt[o]],fit['fit']['channel_weighted_counts'][o])
        close([[float(v/sum(row)) for v in row] for row in cnt[o]],md['channel'][o]);close([float(v/sum(opprior[o])) for v in opprior[o]],md['operation_prior'][o])
    grad=[[.02*v for v in w] for w in md['coef']];loss=.01*sum(v*v for w in md['coef'] for v in w)
    unit=dict(md,temperature=1.)
    for t,w in td:
        y=cls(t['d']);p,_=distribution(unit,t['x'],t['op']);w=float(w);loss-=w*math.log(p[y])
        for i in range(25):
            for k,x in enumerate(t['x']):grad[i][k]+=w*(p[i]-int(i==y))*x
    norm=math.sqrt(sum(v*v for row in grad for v in row));assert norm<1.1e-9 and abs(loss-fit['fit']['objective'])<1e-12
    grid=[]
    for temp,v in fit['fit']['temperature_grid']:
        model=dict(md,temperature=temp);r=-sum(float(w)*math.log(distribution(model,t['x'],t['op'])[0][cls(t['d'])]) for t,w in cd)
        assert abs(r-v)<1e-12;grid.append((temp,r))
    assert min(grid,key=lambda x:(x[1],abs(x[0]-1),x[0]))[0]==md['temperature']
    groups={};comparisons={}
    for sp,rr in [('TRAIN',tr),('CAL',ca),('LOCALTEST',lt)]:
        for dom in ('ALL','MAIN','ARCHIVE','NOVEL','TRANSFER'):
            rs=[r for r in rr if dom=='ALL' or r['domain']==dom]
            if not rs:continue
            k=sp+':'+dom
            for variant in ('JOINT','CONST'):
                m=fit['metrics'][k][variant];v=Counter();stat=defaultdict(list);ws=[]
                for t,w in weights(rs):
                    w=float(w);p,L=distribution(md,t['x'],t['op'])
                    if variant=='CONST':p=md['operation_prior'][str(t['op'])]
                    s=summary(p,L);y=cls(t['d']);z=t['z'];post=s['post'][z];q=s['q'][z]
                    v['nll_prior']-=w*math.log(p[y]);v['nll_post']-=w*math.log(post[y]);v['nll_observation']-=w*math.log(q)
                    v['brier_prior']+=w*sum((x-int(i==y))**2 for i,x in enumerate(p));v['brier_post']+=w*sum((x-int(i==y))**2 for i,x in enumerate(post))
                    for name in m['predicted']:stat[name].append(s[name])
                    ws.append(w)
                for name,x in v.items():assert abs(x-m[name])<1e-11,(k,variant,name,x,m[name])
                for name,vv in stat.items():
                    close(dict(mean=sum(w*x for w,x in zip(ws,vv)),min=min(vv),max=max(vv)),m['predicted'][name])
            # Replay prior decision and post-observation action independently on same actual root.
            ct0={p:Counter() for p in POLICIES};values={p:Counter() for p in POLICIES}
            cc=defaultdict(Counter);N=Counter(r['domain'] for r in rs)
            for r in rs:
                ps={t['op']:t for t in r['pairs']};pre=prefixes[r['id']];aa=pre['incumbent'];ts=dict(pre['targets']);w=F(1,len(N)*N[r['domain']])
                act={};decs={}
                for pol in POLICIES:
                    z=decide(pre,md,pol);op=z['op'];b=z['nobuy']
                    m=b
                    if op:
                        t=ps[op];S=z['beliefs'][str(op)];g=S['rz'][t['z']] if pol=='ROB' else S['gz'][t['z']]
                        m=ts[op] if g>0 else aa
                    chosen=next((o for o,m0 in ts.items() if m==m0),0);best=next((o for o,m0 in ts.items() if b==m0),0)
                    d=ps[chosen]['d'] if chosen else [0,0];own=ps[chosen]['own_delta'] if chosen else [0,0]
                    dn=ps[best]['d'] if best else [0,0];cost=ps[op]['cost'] if op else 0
                    c=ct0[pol];f=values[pol]
                    c['roots']+=1;c['buy']+=bool(op);c['op5']+=op==5;c['op6']+=op==6;c['switch']+=bool(chosen);c['free_switch']+=bool(chosen) and not op;c['physical']+=cost;c['changed_vs_nobuy']+=chosen!=best;c['help_vs_nobuy']+=sum(d)>sum(dn);c['harm_vs_nobuy']+=sum(d)<sum(dn)
                    for i,rho in enumerate(('FREE','MA4')):
                        f['gain_'+rho]+=w*F(d[i],2);f['gain_vs_nobuy_'+rho]+=w*F(d[i]-dn[i],2);f['whole_utility_'+rho]+=w*(F(d[i],2)-F(own[i]+cost,500))
                    f['root_cost']+=w*cost;f['root_utility']+=w*(F(sum(d),4)-F(cost,500));f['incremental_vs_nobuy']+=w*(F(sum(d)-sum(dn),4)-F(cost,500));f['predicted_net']+=float(w)*(z['net'][str(op)] if op else 0)
                    act[pol]=(op,chosen,d,cost,own);decs[pol]=z
                for p0,p1 in [('BAYES','NOBUY'),('FISH','BAYES'),('EFE','BAYES'),('ROB','ROB0')]:
                    x,y=act[p0],act[p1];c=cc[p0+'-'+p1];c['roots']+=1;c['buy_difference']+=bool(x[0])-bool(y[0]);c['new_buy']+=bool(x[0]) and not y[0];c['different_operation']+=x[0]!=y[0];c['different_action']+=x[1]!=y[1];c['help']+=sum(x[2])>sum(y[2]);c['harm']+=sum(x[2])<sum(y[2]);c['physical_delta']+=x[3]-y[3];c['gain_FREE']+=w*F(x[2][0]-y[2][0],2);c['gain_MA4']+=w*F(x[2][1]-y[2][1],2)
                    c['root_utility_delta']+=w*(F(sum(x[2])-sum(y[2]),4)-F(x[3]-y[3],500))
                    if x[0] and not y[0]:
                        S=decs[p0]['beliefs'][str(x[0])]
                        c['new_buy_same_action']+=x[1]==y[1]
                        c['new_buy_zero_hard_evsi']+=S['evsi']<1e-14
                        c['new_buy_mi']+=S['mi']
            for pol in POLICIES:
                c=ct0[pol];f=values[pol];f['min_of_regime_means']=min(f['gain_FREE'],f['gain_MA4'])
                assert dict(c)==fit['local'][k][pol]['counts'],(k,pol,c,fit['local'][k][pol]['counts'])
                close({n:float(v) for n,v in f.items()},fit['local'][k][pol]['point'])
            comparisons[k]={p:{n:float(v) if isinstance(v,F) else v for n,v in c.items()} for p,c in cc.items()}
            groups[k]=dict(roots=len(rs),pairs=sum(len(r['pairs']) for r in rs))
    fresh={family(j['opening']) for j in pl['jobs']};assert len(fresh)==60
    for l in pl['prior_locks']:
        p=ROOT/l['path'];assert sha(p)==l['sha256']
        old={family(j['opening']) for j in read(p).get('jobs',[]) if isinstance(j.get('opening'),list) and len(j['opening'])==4 and all(type(x)==int and 0<=x<49 for x in j['opening'])}
        assert not fresh&old
    out=dict(counts=dict(ct),excluded=len(excluded),train_gradient_norm=norm,objective=loss,temperature_grid=grid,metrics_groups=groups,actual_policy_contrasts=comparisons,opening_families=len(fresh),prior_locks=len(pl['prior_locks']),model_sha256=sha(D/'MODEL.json'))
    (T/'INDEPENDENT.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print({k:v for k,v in out.items() if k!='actual_policy_contrasts'},flush=True)
    for k in ('CAL:ALL','LOCALTEST:ALL'):print(k,comparisons[k],flush=True)
if __name__=='__main__':main()
