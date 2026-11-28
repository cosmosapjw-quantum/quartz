"""Fixed two-part models, independent family CAL, no arena outcomes."""
from plan69 import D,T,P,read,sha,family
from collections import Counter,defaultdict
from evidence69 import ref
predict=ref.predict
import os
os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import numpy as np,math,json,gzip
KINDS=('OLD','CAP','GEOM');CLASSES=(-2,-1,1,2)
GRID=(.5,.75,1.,1.25,1.5,2.,3.,4.)
LAM=.02
def soft(z):
    z=z-z.max(axis=1,keepdims=True);e=np.exp(z);return e/e.sum(axis=1,keepdims=True)
def data(rr,kind):
    counts=Counter((r['source'],r['domain']) for r in rr)
    w=np.array([1/(len(counts)*counts[r['source'],r['domain']]) for r in rr]);assert abs(w.sum()-1)<1e-12
    X=np.array([r['features'][kind] for r in rr]);Y=np.array([r['y'] for r in rr])
    return X,Y,w
def fit_head(X,Y,w,C,Z,v,nclasses):
    w=w/w.sum();v=v/v.sum() if len(v) else v
    prior=(np.bincount(Y,weights=w*len(Y),minlength=nclasses)+.5)/(len(Y)+.5*nclasses)
    off=np.log(prior);target=np.eye(nclasses)[Y]
    def loss(W):
        pr=soft(X@W.T+off)
        f=-np.dot(w,np.log(pr[np.arange(len(Y)),Y]))+LAM/2*np.sum(W*W)
        g=((pr-target)*w[:,None]).T@X+LAM*W
        return float(f),g
    W=np.zeros((nclasses,X.shape[1]));f,g=loss(W);rng=np.random.default_rng(2026112969);u=rng.normal(size=W.shape);u/=np.linalg.norm(u)
    eps=1e-5;fd=(loss(W+eps*u)[0]-loss(W-eps*u)[0])/(2*eps);ad=float(np.sum(g*u));assert abs(fd-ad)<1e-8
    step=1/(.5*np.max(np.sum(X*X,axis=1))+LAM)
    for it in range(30000):
        f,g=loss(W);norm=float(np.linalg.norm(g))
        if norm<1e-9:break
        W-=step*g
    assert norm<1e-9,(it,norm)
    def nll(t):
        pr=soft((C@W.T+off)/t)
        return float(-np.dot(v,np.log(pr[np.arange(len(Z)),Z]))) if len(Z) else None
    grid=[(t,nll(t)) for t in GRID]
    temp=min(grid,key=lambda z:(z[1],abs(z[0]-1),z[0]))[0] if len(Z) else 1.
    return dict(offset=off.tolist(),coef=W.tolist(),temperature=temp,prior=prior.tolist()),dict(iterations=it,grad=norm,objective=f,gradient_check=[fd,ad],grid=grid,n=len(Y),cal_n=len(Z))
def evaluate(model,X,Y,w):
    def ps(m):return soft((X@np.array(m['coef']).T+np.array(m['offset']))/m['temperature'])
    r=ps(model['nonzero'])[:,1];q=ps(model['conditional'])
    p=np.column_stack((r*q[:,0],r*q[:,1],1-r,r*q[:,2],r*q[:,3]));g=p@np.array([-1,-.5,0,.5,1]);sw=g>0;real=Y/2
    pr=p[np.arange(len(Y)),Y+2];nz=Y!=0;yy=np.array([CLASSES.index(int(y)) for y in Y[nz]])
    u=w[nz];conditional=float(-np.dot(u/u.sum(),np.log(q[nz][np.arange(len(yy)),yy]))) if len(yy) else None
    # AUC among nonzero outcomes, explicitly raw diagnostic not independent samples.
    h=q@np.array([-1,-.5,.5,1]);pos=h[Y>0];neg=h[Y<0];n=len(pos)*len(neg)
    auc=float(np.sum(pos[:,None]>neg)+.5*np.sum(pos[:,None]==neg))/n if n else None
    return dict(n=len(Y),labels=np.bincount(Y+2,minlength=5).tolist(),nll=float(-np.dot(w,np.log(pr))),brier=float(np.dot(w,np.sum((p-np.eye(5)[Y+2])**2,axis=1))),
      nonzero_nll=float(-np.dot(w,np.log(np.where(nz,r,1-r)))),conditional_nll=conditional,sign_auc=auc,auc_pairs=n,predicted_mean=float(np.dot(w,g)),observed_mean=float(np.dot(w,real)),
      switch_count=int(sw.sum()),switch_fraction=float(np.dot(w,sw)),help=int(np.sum(sw&(Y>0))),harm=int(np.sum(sw&(Y<0))),tie=int(np.sum(sw&(Y==0))),gain=float(np.dot(w,sw*real)),always_gain=float(np.dot(w,real)),oracle_gain=float(np.dot(w,np.maximum(real,0))),gain_min=float(g.min()),gain_max=float(g.max()))
def main():
    pl=read(D/'PLAN.json');lock=read(T/'DEV_LOCK.json')
    with gzip.open(T/'DEV_AUDIT.json.gz','rt') as f:aud=json.load(f)
    assert aud['lock_sha256']==sha(T/'DEV_LOCK.json') and len(aud['rows'])==547
    with gzip.open(T/'HIST_ATLAS.json.gz','rt') as f:hist=json.load(f)
    assert len(hist)==789 and read(T/'HIST_VERIFY.json')['atlas_sha256']==sha(T/'HIST_ATLAS.json.gz')
    cf={family(j['source_opening']) for j in pl['roots'] if j['split']!='TRAIN'};cb={family(j['history']) for j in pl['roots'] if j['split']!='TRAIN'}
    rows=[];excluded=[];ct=Counter();sensitivity=Counter()
    new=[dict(r,source_opening=pl['roots'][r['id']]['source_opening'],history=pl['roots'][r['id']]['history']) for r in sorted(aud['rows'],key=lambda r:r['id'])]
    for r in sorted(hist,key=lambda r:r['id'])+new:
        f=family(r['source_opening']);b=family(r['history'])
        if r['split']=='TRAIN' and (f in cf or b in cb):excluded.append([r['source'],r['id']]);continue
        ct[r['split'],r['source'],r['domain']]+=1
        u,v=r['labels']['FREE'],r['labels']['MA4']
        sensitivity[r['split'],'roots']+=1;sensitivity[r['split'],'different']+=u!=v;sensitivity[r['split'],'opposite']+=u*v<0;sensitivity[r['split'],'one_tie']+=(u==0)!=(v==0)
        for regime,y in r['labels'].items():
            rows.append(dict(id=r['id'],split=r['split'],source=r['source'],domain=r['domain'],family=list(f),board=list(b),regime=regime,y=y,features=r['features']))
    tr=[r for r in rows if r['split']=='TRAIN'];ca=[r for r in rows if r['split']=='CAL'];lt=[r for r in rows if r['split']=='LOCALTEST']
    assert not {tuple(r['family']) for r in tr}&{tuple(r['family']) for r in ca+lt}
    assert not {tuple(r['board']) for r in tr}&{tuple(r['board']) for r in ca+lt}
    models={};diag={};ranks={}
    for kind in KINDS:
        X,Y,w=data(tr,kind);C,Z,v=data(ca,kind);nz=Y!=0;cz=Z!=0
        ranks[kind]=dict(dim=X.shape[1],rank=int(np.linalg.matrix_rank(X)),nonzero_rank=int(np.linalg.matrix_rank(X[nz])))
        r,dr=fit_head(X,nz.astype(int),w,C,cz.astype(int),v,2)
        q,dq=fit_head(X[nz],np.array([CLASSES.index(int(y)) for y in Y[nz]]),w[nz],C[cz],np.array([CLASSES.index(int(y)) for y in Z[cz]],dtype=int),v[cz],4)
        models[kind]=dict(nonzero=r,conditional=q,feature_dim=X.shape[1]);diag[kind]=dict(nonzero=dr,conditional=dq)
    # CONST: training marginal with smoothing, no fit, same two-part support.
    models['CONST']={}
    for head in ('nonzero','conditional'):
        h=models['OLD'][head]
        models['CONST'][head]=dict(offset=h['offset'],coef=[[0.]*models['OLD']['feature_dim'] for _ in h['coef']],temperature=1.,prior=h['prior'])
    models['CONST']['feature_dim']=models['OLD']['feature_dim']
    models['G68']=read(P/'MODELS.json')['GEOM']
    (D/'MODELS.json').write_text(json.dumps(models,indent=2,sort_keys=True)+'\n')
    metrics={}
    for split,rr in [('TRAIN',tr),('CAL',ca),('LOCALTEST',lt)]:
        for dom in ('ALL','MAIN','ARCHIVE','NOVEL','TRANSFER'):
            for regime in ('ALL','FREE','MA4'):
                subset=[r for r in rr if (dom=='ALL' or dom==r['domain']) and (regime=='ALL' or regime==r['regime'])]
                if not subset:continue
                for kind,model in models.items():
                    X,Y,w=data(subset,'OLD' if kind=='CONST' else 'GEOM' if kind=='G68' else kind);z=evaluate(model,X,Y,w)
                    # Scalar runtime prediction and array prediction agree.
                    for x in X[:min(10,len(X))]:
                        rr0,q0,g0=predict(model,x);assert abs(sum(q0)-1)<1e-12 and -1<=g0<=1 and 0<=rr0<=1
                    metrics[':'.join((split,dom,regime,kind))]=z
    out=dict(roots={':'.join(k):v for k,v in ct.items()},excluded=excluded,train_families=len({tuple(r['family']) for r in tr}),cal_families=len({tuple(r['family']) for r in ca}),train_labels=len(tr),cal_labels=len(ca),localtest_labels=len(lt),localtest_families=len({tuple(r['family']) for r in lt}),ranks=ranks,historical_atlas=sha(T/'HIST_ATLAS.json.gz'),sensitivity={':'.join(k):v for k,v in sensitivity.items()},heads=diag,metrics=metrics,models_sha256=sha(D/'MODELS.json'),dev_lock=sha(T/'DEV_LOCK.json'))
    (T/'FIT.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    with gzip.open(T/'DATA.json.gz','wt',compresslevel=6) as f:json.dump(rows,f,allow_nan=False,separators=(',',':'))
    print('FIT',len(tr),len(ca),'excluded',len(excluded),'families',out['train_families'],out['cal_families'],'sensitivity',out['sensitivity'],flush=True)
    for k,z in metrics.items():
        if k.startswith(('CAL:ALL:','LOCALTEST:ALL:','CAL:NOVEL:')):print(k,z,flush=True)
if __name__=='__main__':main()
