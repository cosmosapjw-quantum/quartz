"""Re-estimated joint prior and conditional channel; old frozen control retained."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from plan71 import D,T,P,read,sha,family
from channel71 import basis,likelihood,dist,partition_diagnostic,old,POLICIES,DVAL
from collections import Counter,defaultdict
import numpy as np,math,json,gzip
GRID=(.5,.75,1.,1.25,1.5,2.,3.,4.);RIDGE=.02
def cls(d):return 5*(d[0]+2)+d[1]+2
def data(rr):
    cnt=Counter((r['source'],r['domain']) for r in rr)
    w=np.array([1/(len(cnt)*cnt[r['source'],r['domain']]*len(r['pairs'])) for r in rr for t in r['pairs']])
    ps=[t for r in rr for t in r['pairs']]
    assert abs(w.sum()-1)<1e-12
    return np.array([t['x'] for t in ps]),np.array([cls(t['d']) for t in ps]),np.array([t['z'] for t in ps]),w,ps
def soft(z):
    e=np.exp(z-z.max(axis=1,keepdims=True));return e/e.sum(axis=1,keepdims=True)
def optimize(X,Y,w,offset,k,seed):
    n=len(Y);one=np.eye(k)[Y]
    def loss(W):
        pr=soft(X@W.T+offset);f=-np.dot(w,np.log(pr[np.arange(n),Y]))+RIDGE/2*np.sum(W*W)
        g=((pr-one)*w[:,None]).T@X+RIDGE*W
        return float(f),g
    W=np.zeros((k,X.shape[1]));f,g=loss(W);rng=np.random.default_rng(seed);u=rng.normal(size=W.shape);u/=np.linalg.norm(u)
    fd=(loss(W+1e-5*u)[0]-loss(W-1e-5*u)[0])/(2e-5);ad=float(np.sum(g*u));assert abs(fd-ad)<1e-8
    step=1/(.5*np.max(np.sum(X*X,axis=1))+RIDGE)
    for it in range(40000):
        f,g=loss(W);norm=float(np.linalg.norm(g))
        if norm<1e-9:break
        W-=step*g
    assert norm<1e-9,(it,norm)
    return W,dict(iterations=it,grad=norm,objective=f,gradient_check=[fd,ad],rank=int(np.linalg.matrix_rank(X)))
def fit(tr,ca):
    X,Y,Z,w,ps=data(tr);C,V,CZ,cw,cp=data(ca);n=len(Y)
    prior=(np.bincount(Y,weights=w*n,minlength=25)+.5)/(n+12.5);off=np.log(prior)
    W,a=optimize(X,Y,w,off,25,2026112971)
    def nll(t):
        p=soft((C@W.T+off)/t);return float(-np.dot(cw,np.log(p[np.arange(len(V)),V])))
    grid=[(t,nll(t)) for t in GRID];temp=min(grid,key=lambda t:(t[1],abs(t[0]-1),t[0]))[0]
    ch={};cnt={};center={};oppri={}
    for op in (5,6):
        arr=np.full((25,3),.5);pr=np.full(25,.5);mask=np.array([t['op']==op for t in ps]);v=w[mask]
        center[str(op)]=(v@X[mask]/v.sum()).tolist()
        for y,z,wt,t in zip(Y,Z,w,ps):
            if t['op']==op:arr[y,z]+=wt*n;pr[y]+=wt*n
        ch[str(op)]=(arr/arr.sum(axis=1,keepdims=True)).tolist();cnt[str(op)]=arr.tolist();oppri[str(op)]=(pr/pr.sum()).tolist()
    H=np.array([basis(x,center[str(t['op'])],'COND')[y] for x,t,y in zip(X,ps,Y)])
    LO=np.log(np.array([ch[str(t['op'])][y] for t,y in zip(ps,Y)]))
    A,b=optimize(H,Z,w,LO,3,2026112972)
    return dict(offset=off.tolist(),coef=W.tolist(),temperature=temp,prior=prior.tolist(),channel=ch,operation_prior=oppri,center=center,channel_coef=A.tolist()),dict(prior=a,channel=b,temperature_grid=grid,channel_weighted_counts=cnt,train_classes=np.bincount(Y,minlength=25).tolist(),cal_classes=np.bincount(V,minlength=25).tolist())
def evaluate(rr,doc,kind):
    X,Y,Z,w,ps=data(rr);out=Counter();c=Counter();md=doc['O70'] if kind=='O70' else doc['joint']
    for x,y,z,wt,t in zip(X,Y,Z,w,ps):
        p,L=old.dist(md,x,t['op']) if kind=='O70' else dist(md,x,t['op'],kind)
        s=old.summary(p,L);v=s['post'][z];d=t['d']
        out['conditional_nll']-=wt*math.log(L[y,z]);out['z_nll']-=wt*math.log(s['q'][z]);out['prior_nll']-=wt*math.log(p[y]);out['post_nll']-=wt*math.log(v[y])
        out['prior_brier']+=wt*sum((a-int(i==y))**2 for i,a in enumerate(p));out['post_brier']+=wt*sum((a-int(i==y))**2 for i,a in enumerate(v))
        for k in ('mi','evsi','fish','smooth','coinfo','fisher_kl','rob_evsi'):out[k]+=wt*s[k]
        g=s['g'];gz=s['gz'][z];out['always_pair_net']+=wt*((int(gz>0)-int(g>0))*sum(d)/4-t['cost']/500)
        c['pairs']+=1;c['op'+str(t['op'])]+=1;c['both_zero']+=d==[0,0];c['opposite']+=d[0]*d[1]<0;c['prior_switch']+=g>0;c['post_switch']+=gz>0;c['changed']+=(g>0)!=(gz>0)
        c['evsi_positive_price']+=s['evsi']>.002;c['zero_evsi']+=s['evsi']<1e-14
    return dict(point=dict(out),counts=dict(c))
def local(rr,doc):
    N=Counter((r['source'],r['domain']) for r in rr);out={}
    for pol in POLICIES:
        c=Counter();v=Counter()
        for r in rr:
            w=1/(len(N)*N[r['source'],r['domain']]);ps={t['op']:t for t in r['pairs']}
            md=doc['O70'] if pol=='O70' else doc['joint'];kind='POOL' if pol=='POOL' else pol if pol in ('CUTG','CUTS') else 'COND';robust=pol in ('ROB0','ROB');key='rob' if robust else 'g'
            S={o:old.summary(*(old.dist(md,t['x'],o) if pol=='O70' else dist(md,t['x'],o,kind))) for o,t in ps.items()}
            best=0;B=0.
            for op in sorted(ps,key=lambda k:ps[k]['target']):
                if S[op][key]>B:best=op;B=S[op][key]
            chosen=best;buy=0;net=0.
            if pol not in ('NOBUY','ROB0'):
                for op in sorted(ps):
                    z=S[op];q=(z['rob_post_value'] if robust else z['post_value'])-B-.002
                    if q>net:buy=op;net=q
            if buy:chosen=buy if (S[buy]['rz' if robust else 'gz'][ps[buy]['z']])>0 else 0
            d=ps[chosen]['d'] if chosen else [0,0];own=ps[chosen]['own_delta'] if chosen else [0,0];dn=ps[best]['d'] if best else [0,0];cost=ps[buy]['cost'] if buy else 0
            c['roots']+=1;c['buy']+=buy!=0;c['switch']+=chosen!=0;c['physical']+=cost;c['changed_vs_nobuy']+=chosen!=best;c['help']+=sum(d)>sum(dn);c['harm']+=sum(d)<sum(dn);c['free_expand']+=chosen==6 and buy==0;c['free_focus']+=chosen==5 and buy==0
            for i,rho in enumerate(('FREE','MA4')):
                v['gain_'+rho]+=w*d[i]/2;v['whole_utility_'+rho]+=w*(d[i]/2-(own[i]+cost)/500)
            v['root_utility']+=w*(sum(d)/4-cost/500);v['incremental_vs_nobuy']+=w*((sum(d)-sum(dn))/4-cost/500);v['predicted_net']+=w*net
        out[pol]=dict(counts=dict(c),point=dict(v))
    return out
def cuts(rr,doc):
    X,Y,Z,w,ps=data(rr);md=doc['joint'];out={}
    for kind in ('CUTG','CUTS','POOL'):
        v=Counter();c=Counter();e=0.
        for x,y,z,wt,t in zip(X,Y,Z,w,ps):
            p,L=dist(md,x,t['op'],'COND');M=likelihood(md,x,t['op'],kind);u=partition_diagnostic(p,L,M)
            for k,v0 in u.items():v[k]+=wt*v0
            e=max(e,abs(u['chain_residual']));s=old.summary(p,L);q=old.summary(p,M);c['pairs']+=1;c['post_action_disagrees']+=(s['gz'][z]>0)!=(q['gz'][z]>0)
            v['actual_conditional_nll_delta']+=wt*math.log(L[y,z]/M[y,z]);v['actual_posterior_nll_delta']+=wt*math.log(s['post'][z][y]/q['post'][z][y])
            v['realized_pair_action_gain']+=wt*(int(s['gz'][z]>0)-int(q['gz'][z]>0))*sum(t['d'])/4
        out[kind]=dict(point=dict(v),counts=dict(c),max_chain_residual=e)
    return out
def main():
    pl=read(D/'PLAN.json');lock=read(T/'DEV_LOCK.json');hp=read(P/'PLAN.json');hf=read(P/'FIT.json')
    assert hf['model_sha256']==sha(P/'MODEL.json')
    with gzip.open(T/'DEV_AUDIT.json.gz','rt') as f:aud=json.load(f)
    assert aud['lock_sha256']==sha(T/'DEV_LOCK.json') and len(aud['rows'])==1307
    with gzip.open(P/'DATA.json.gz','rt') as f:hist=[r for r in json.load(f) if r['split']=='TRAIN']
    assert len(hist)==hf['splits']['TRAIN']['roots']==547
    cf={family(j['source_opening']) for j in pl['roots'] if j['split']!='TRAIN'};cb={family(j['history']) for j in pl['roots'] if j['split']!='TRAIN'}
    rows=[];ex=[]
    for r in hist:
        r['source']='HIST'
        if tuple(r['family_key']) in cf or tuple(r['board']) in cb:ex.append(['HIST',r['id']]);continue
        rows.append(r)
    for r in sorted(aud['rows'],key=lambda r:r['id']):
        j=pl['roots'][r['id']];assert j['split']==r['split'] and j['domain']==r['domain']
        f=family(j['source_opening']);b=family(j['history'])
        if r['split']=='TRAIN' and (f in cf or b in cb):ex.append(['NEW',r['id']]);continue
        r.update(source='NEW',family_key=list(f),board=list(b));rows.append(r)
    tr=[r for r in rows if r['split']=='TRAIN'];ca=[r for r in rows if r['split']=='CAL'];lt=[r for r in rows if r['split']=='LOCALTEST']
    assert not {tuple(r['family_key']) for r in tr}&{tuple(r['family_key']) for r in ca+lt}
    assert not {tuple(r['board']) for r in tr}&{tuple(r['board']) for r in ca+lt}
    model,fa=fit(tr,ca);parent=read(P/'MODEL.json')
    doc=dict(joint=model,G68=parent['G68'],O70=parent['joint'],plan=sha(D/'PLAN.json'),dev_lock=sha(T/'DEV_LOCK.json'),historical_data=sha(P/'DATA.json.gz'),lambda_price=.002,tau=.1)
    path=D/'MODEL.json';path.write_text(json.dumps(doc,indent=2,sort_keys=True)+'\n')
    met={};loc={};cut={};splits={}
    for sp,rr in [('TRAIN',tr),('CAL',ca),('LOCALTEST',lt)]:
        splits[sp]=dict(roots=len(rr),pairs=sum(len(r['pairs']) for r in rr),families=len({tuple(r['family_key']) for r in rr}))
        for dom in ('ALL','MAIN','ARCHIVE','NOVEL','TRANSFER'):
            rs=[r for r in rr if dom=='ALL' or r['domain']==dom]
            if not rs:continue
            k=sp+':'+dom
            met[k]={v:evaluate(rs,doc,v) for v in ('O70','POOL','COND','CUTG','CUTS')};loc[k]=local(rs,doc);cut[k]=cuts(rs,doc)
    out=dict(splits=splits,excluded=ex,fit=fa,metrics=met,local=loc,cuts=cut,model_sha256=sha(path),dev_lock=sha(T/'DEV_LOCK.json'))
    (T/'FIT.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
    with gzip.open(T/'DATA.json.gz','wt',compresslevel=6) as f:json.dump(rows,f,allow_nan=False,separators=(',',':'))
    print('FIT',splits,'excluded',ex,'gradient',fa['prior']['grad'],fa['channel']['grad'],'T',model['temperature'],flush=True)
    for k in ('CAL:ALL','LOCALTEST:ALL'):
        print(k,met[k],flush=True);print(k,'local',loc[k],flush=True);print(k,'cuts',cut[k],flush=True)
if __name__=='__main__':main()
