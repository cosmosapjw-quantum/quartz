"""Joint categorical potential outcomes and a train-only observation likelihood."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from plan70 import D,T,P,read,sha,family
from gvoc70 import summary,dist,DVAL,U,POLICIES,LAM,TAU,ETA
from collections import Counter,defaultdict
import numpy as np,math,json,gzip
GRID=(.5,.75,1.,1.25,1.5,2.,3.,4.);RIDGE=.02
def soft(z):
    x=z-z.max(axis=1,keepdims=True);e=np.exp(x);return e/e.sum(axis=1,keepdims=True)
def cls(d):
    a,b=d;assert -2<=a<=2 and -2<=b<=2;return 5*(a+2)+b+2
def data(rr):
    counts=Counter(r['domain'] for r in rr)
    w=np.array([1/(len(counts)*counts[r['domain']]*len(r['pairs'])) for r in rr for t in r['pairs']])
    assert abs(w.sum()-1)<1e-12
    pairs=[t for r in rr for t in r['pairs']]
    X=np.array([t['x'] for t in pairs]);Y=np.array([cls(t['d']) for t in pairs]);Z=np.array([t['z'] for t in pairs])
    return X,Y,Z,w,pairs
def fit(tr,ca):
    X,Y,Z,w,ps=data(tr);C,V,CZ,cw,cp=data(ca);n=len(Y)
    prior=(np.bincount(Y,weights=w*n,minlength=25)+.5)/(n+12.5);off=np.log(prior);one=np.eye(25)[Y]
    def loss(W):
        p=soft(X@W.T+off);f=-np.dot(w,np.log(p[np.arange(n),Y]))+RIDGE/2*np.sum(W*W)
        g=((p-one)*w[:,None]).T@X+RIDGE*W
        return float(f),g
    W=np.zeros((25,X.shape[1]));f,g=loss(W);rng=np.random.default_rng(2026112970);u=rng.normal(size=W.shape);u/=np.linalg.norm(u)
    fd=(loss(W+1e-5*u)[0]-loss(W-1e-5*u)[0])/(2e-5);ad=float(np.sum(g*u));assert abs(fd-ad)<1e-8
    step=1/(.5*np.max(np.sum(X*X,axis=1))+RIDGE)
    for it in range(40000):
        f,g=loss(W);norm=float(np.linalg.norm(g))
        if norm<1e-9:break
        W-=step*g
    assert norm<1e-9,(it,norm)
    def nll(t):
        p=soft((C@W.T+off)/t);return float(-np.dot(cw,np.log(p[np.arange(len(V)),V])))
    grid=[(t,nll(t)) for t in GRID];temp=min(grid,key=lambda t:(t[1],abs(t[0]-1),t[0]))[0]
    ch={};cnt={};oppri={}
    for op in (5,6):
        arr=np.full((25,3),.5);pr=np.full(25,.5)
        for y,z,wt,t in zip(Y,Z,w,ps):
            if t['op']==op:arr[y,z]+=wt*n;pr[y]+=wt*n
        ch[str(op)]=(arr/arr.sum(axis=1,keepdims=True)).tolist();cnt[str(op)]=arr.tolist();oppri[str(op)]=(pr/pr.sum()).tolist()
    model=dict(offset=off.tolist(),coef=W.tolist(),temperature=temp,prior=prior.tolist(),channel=ch,operation_prior=oppri)
    audit=dict(iterations=it,grad=norm,objective=f,gradient_check=[fd,ad],temperature_grid=grid,channel_weighted_counts=cnt,rank=int(np.linalg.matrix_rank(X)),train_classes=np.bincount(Y,minlength=25).tolist(),cal_classes=np.bincount(V,minlength=25).tolist())
    return model,audit
def weighted_correlation(x,y,w):
    x=np.array(x);y=np.array(y);w=np.array(w);w=w/w.sum();dx=x-w@x;dy=y-w@y
    den=math.sqrt(float(w@(dx*dx))*float(w@(dy*dy)))
    return float(w@(dx*dy)/den) if den else None
def evaluate(rr,model,constant=False):
    X,Y,Z,w,ps=data(rr);counts=Counter();S=[];joint=np.zeros((25,3))
    nll0=nll1=nllz=brier0=brier1=0.
    for x,y,z,wt,t in zip(X,Y,Z,w,ps):
        p,L=dist(model,x,t['op'])
        if constant:p=np.asarray(model['operation_prior'][str(t['op'])])
        s=summary(p,L);S.append(s);post=np.asarray(s['post'][z]);q=s['q'][z]
        nll0-=wt*math.log(p[y]);nll1-=wt*math.log(post[y]);nllz-=wt*math.log(q)
        one=np.eye(25)[y];brier0+=wt*float(np.sum((p-one)**2));brier1+=wt*float(np.sum((post-one)**2));joint[y,z]+=wt
        d=t['d'];counts['pairs']+=1;counts['both_zero']+=d==[0,0];counts['opposite']+=d[0]*d[1]<0;counts['one_tie']+=(d[0]==0)!=(d[1]==0);counts['different']+=d[0]!=d[1];counts['free_calls']+=t['cost']==0
        counts['positive_mean']+=sum(d)>0;counts['negative_mean']+=sum(d)<0
    vals={}
    for k in ('evsi','rob_evsi','fish','smooth','var','mi','fisher_kl','coinfo','mi_F','mi_M'):
        q=np.array([s[k] for s in S]);vals[k]=dict(mean=float(w@q),min=float(q.min()),max=float(q.max()))
    e=np.array([s['fish']-s['smooth'] for s in S]);f=np.array([s['fisher_kl']-s['mi'] for s in S])
    y=np.array([sum(t['d'])/4 for t in ps])
    effect=np.array([(int(s['gz'][z]>0)-int(s['g']>0))*yy-t['cost']*LAM for s,z,yy,t in zip(S,Z,y,ps)])
    def mi(j):
        j=np.asarray(j);den=j.sum(axis=1)[:,None]*j.sum(axis=0)[None,:];m=j>0
        return float(np.sum(j[m]*np.log(j[m]/den[m])))
    j=joint.reshape(5,5,3);mi0=mi(joint);c0=mi(j.sum(axis=1))+mi(j.sum(axis=0))-mi0
    return dict(n=len(ps),roots=len(rr),counts=dict(counts),nll_prior=nll0,nll_post=nll1,nll_observation=nllz,brier_prior=brier0,brier_post=brier1,
      predicted=vals,fish_mae=float(w@np.abs(e)),fish_bias=float(w@e),fisher_kl_mae=float(w@np.abs(f)),fisher_kl_bias=float(w@f),
      empirical_mi_pooled=mi0,empirical_coinfo_pooled=c0,
      corr_coinfo_realized_pair_net=weighted_correlation([s['coinfo'] for s in S],effect,w),
      corr_mi_realized_pair_net=weighted_correlation([s['mi'] for s in S],effect,w),
      corr_fish_realized_pair_net=weighted_correlation([s['fish'] for s in S],effect,w),
      corr_evsi_realized_pair_net=weighted_correlation([s['evsi'] for s in S],effect,w),
      realized_pair_acquisition_net=float(w@effect),joint=joint.tolist())
def local(rr,model):
    n=Counter(r['domain'] for r in rr);out={}
    for policy in POLICIES:
        cs=Counter();f=Counter()
        for r in rr:
            w=1/(len(n)*n[r['domain']]);S={t['op']:summary(*dist(model,t['x'],t['op'])) for t in r['pairs']};ps={t['op']:t for t in r['pairs']}
            robust=policy in ('ROB0','ROB');key='rob' if robust else 'g'
            best=0;B=0.
            for op in sorted(ps,key=lambda k:ps[k]['target']):
                if S[op][key]>B:best=op;B=S[op][key]
            chosen=best;buy=0;net=0
            if policy not in ('NOBUY','ROB0'):
                for op in sorted(ps):
                    s=S[op];v=s['rob_post_value'] if robust else max(0,s['g'])+s['fish'] if policy=='FISH' else s['post_value']
                    u=v-B-LAM+(ETA*s['mi'] if policy=='EFE' else 0)
                    if u>net:buy=op;net=u
            if buy:
                s=S[buy];z=ps[buy]['z'];chosen=buy if (s['rz'][z] if robust else s['gz'][z])>0 else 0
            d=ps[chosen]['d'] if chosen else [0,0];own=ps[chosen]['own_delta'] if chosen else [0,0];cost=ps[buy]['cost'] if buy else 0
            dn=ps[best]['d'] if best else [0,0]
            cs['roots']+=1;cs['buy']+=bool(buy);cs['op5']+=buy==5;cs['op6']+=buy==6;cs['switch']+=bool(chosen);cs['free_switch']+=bool(chosen) and not buy;cs['physical']+=cost;cs['changed_vs_nobuy']+=chosen!=best
            cs['help_vs_nobuy']+=sum(d)>sum(dn);cs['harm_vs_nobuy']+=sum(d)<sum(dn)
            for i,k in enumerate(('FREE','MA4')):
                f['gain_'+k]+=w*d[i]/2;f['gain_vs_nobuy_'+k]+=w*(d[i]-dn[i])/2;f['whole_utility_'+k]+=w*(d[i]/2-(own[i]+cost)*LAM)
            f['root_cost']+=w*cost;f['root_utility']+=w*(sum(d)/4-cost*LAM);f['incremental_vs_nobuy']+=w*((sum(d)-sum(dn))/4-cost*LAM);f['predicted_net']+=w*net
        f['min_of_regime_means']=min(f['gain_FREE'],f['gain_MA4']);out[policy]=dict(counts=dict(cs),point=dict(f))
    return out
def main():
    pl=read(D/'PLAN.json');lock=read(T/'DEV_LOCK.json')
    with gzip.open(T/'DEV_AUDIT.json.gz','rt') as f:aud=json.load(f)
    assert aud['lock_sha256']==sha(T/'DEV_LOCK.json') and len(aud['rows'])==930
    cf={family(j['source_opening']) for j in pl['roots'] if j['split']!='TRAIN'};cb={family(j['history']) for j in pl['roots'] if j['split']!='TRAIN'}
    rows=[];ex=[]
    for r in sorted(aud['rows'],key=lambda r:r['id']):
        j=pl['roots'][r['id']];assert j['split']==r['split'] and j['domain']==r['domain']
        fam=family(j['source_opening']);b=family(j['history'])
        if r['split']=='TRAIN' and (fam in cf or b in cb):ex.append(r['id']);continue
        r.update(family_key=list(fam),board=list(b));rows.append(r)
    tr=[r for r in rows if r['split']=='TRAIN'];ca=[r for r in rows if r['split']=='CAL'];lt=[r for r in rows if r['split']=='LOCALTEST']
    assert not {tuple(r['family_key']) for r in tr}&{tuple(r['family_key']) for r in ca+lt}
    assert not {tuple(r['board']) for r in tr}&{tuple(r['board']) for r in ca+lt}
    model,fa=fit(tr,ca);g68=read(P/'MODELS.json')['G68'];assert g68==read(P.parent/'quartz_origin68_reply_20261129'/'MODELS.json')['GEOM']
    path=D/'MODEL.json';path.write_text(json.dumps(dict(joint=model,G68=g68,plan=sha(D/'PLAN.json'),dev_lock=sha(T/'DEV_LOCK.json'),lambda_price=LAM,tau=TAU,eta=ETA),indent=2,sort_keys=True)+'\n')
    metrics={};local0={};splits={}
    for sp,rr in [('TRAIN',tr),('CAL',ca),('LOCALTEST',lt)]:
        splits[sp]=dict(roots=len(rr),pairs=sum(len(r['pairs']) for r in rr),families=len({tuple(r['family_key']) for r in rr}))
        for dom in ('ALL','MAIN','ARCHIVE','NOVEL','TRANSFER'):
            rs=[r for r in rr if dom=='ALL' or r['domain']==dom]
            if not rs:continue
            k=sp+':'+dom;metrics[k]=dict(JOINT=evaluate(rs,model),CONST=evaluate(rs,model,True));local0[k]=local(rs,model)
    out=dict(splits=splits,excluded=ex,fit=fa,metrics=metrics,local=local0,model_sha256=sha(path),dev_lock=sha(T/'DEV_LOCK.json'))
    (T/'FIT.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
    with gzip.open(T/'DATA.json.gz','wt',compresslevel=6) as f:json.dump(rows,f,allow_nan=False,separators=(',',':'))
    print('FIT',splits,'excluded',ex,'gradient',fa['grad'],'T',model['temperature'],'classes',fa['train_classes'],flush=True)
    for k in ('CAL:ALL','CAL:MAIN','CAL:ARCHIVE','CAL:NOVEL','LOCALTEST:ALL'):
        m=metrics[k]['JOINT'];print(k,'metrics',{a:v for a,v in m.items() if a not in ('joint','predicted')},'predicted',m['predicted'],flush=True)
        print(k,'local',local0[k],flush=True)
if __name__=='__main__':main()
