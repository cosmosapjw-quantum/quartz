"""Finite categorical belief and an explicit pre/post acquisition policy.
No observed leaf, terminal label, model ID or domain enters predecision features.
"""
import math
import numpy as np
DVAL=np.array([(a/2,b/2) for a in range(-2,3) for b in range(-2,3)],dtype=np.float64)
U=DVAL.mean(axis=1)
LAM=.002;TAU=.1;ETA=.02
POLICIES=('NOBUY','BAYES','FISH','EFE','ROB0','ROB')
def bin_z(v):
    assert -1<=v<=1
    return 0 if v< -1/3 else 2 if v>1/3 else 1
def features(pre,op):
    a=pre['incumbent'];b=dict(pre['targets'])[op];assert a!=b
    e={m:(n,w,p) for m,n,w,p in pre['edges']};bd={m:(l,u) for m,l,u in pre['bounds']}
    def q(m):
        n,w,_=e[m];l,u=bd[m]
        return float(l) if l==u else max(l,min(u,w/n)) if n else None
    qa,qb=q(a),q(b);na,wa,pa=e[a];nb,wb,pb=e[b]
    va=0. if qa is None else qa;vb=0. if qb is None else qb
    z=[1.,int(op==5),len(pre['history'])/49,len(pre['safe'])/len(e),va,vb,int(qb is None),(vb-va)/2,nb/4,na/4,pb,pa]
    geom=dict(pre['geometry'])
    def v(m):
        y=geom[m];return [c/(1+c) for c in y[:6]]+[y[6]/max(1,y[7])]
    x,y=v(a),v(b);z+=x+y+[(j-i)/2 for i,j in zip(x,y)]
    assert len(z)==33 and all(math.isfinite(v) and abs(v)<=1.000000000001 for v in z)
    return z
def soft(z):
    e=np.exp(z-np.max(z));return e/e.sum()
def dist(model,x,op):
    p=soft((np.asarray(model['offset'])+np.asarray(model['coef'])@np.asarray(x))/model['temperature'])
    L=np.asarray(model['channel'][str(op)],dtype=np.float64)
    assert p.shape==(25,) and L.shape==(25,3)
    return p,L
def entropy(p):
    p=np.asarray(p);v=p[p>0];return float(-np.sum(v*np.log(v)))
def summary(p,L):
    p=np.asarray(p);L=np.asarray(L)
    q=p@L
    assert np.all(q>0) and np.all(p>0) and abs(p.sum()-1)<1e-12 and np.max(np.abs(L.sum(axis=1)-1))<1e-12
    post=p[:,None]*L/q[None,:]
    means=p@DVAL;after=post.T@DVAL
    assert np.max(np.abs(q@after-means))<1e-12
    g=float(means.mean());gz=after.mean(axis=1);rob=float(means.min());rz=after.min(axis=1)
    pre=max(0.,g);postv=float(q@np.maximum(0.,gz));evsi=max(0.,postv-pre)
    rb=max(0.,rob);rv=float(q@np.maximum(0.,rz))
    var=float(q@((gz-g)**2))
    pi=1/(1+math.exp(-g/TAU));fish=pi*(1-pi)*var/(2*TAU)
    smooth=float(q@(TAU*np.logaddexp(0,gz/TAU))-TAU*np.logaddexp(0,g/TAU))
    mi=float(np.sum(p[:,None]*L*np.log(L/q[None,:])))
    fkl=float(.5*np.sum(q[None,:]*(post-p[:,None])**2/p[:,None]))
    j=(p[:,None]*L).reshape(5,5,3)
    def I(t):
        # joint array latent marginal and z
        t=np.asarray(t);den=t.sum(axis=1)[:,None]*t.sum(axis=0)[None,:]
        return float(np.sum(t*np.log(t/den)))
    i1=I(j.sum(axis=1));i2=I(j.sum(axis=0));co=i1+i2-mi
    assert mi>=-1e-12 and fkl>=0 and smooth>=-1e-12
    return dict(mean=means.tolist(),g=g,gz=gz.tolist(),rob=rob,rz=rz.tolist(),q=q.tolist(),prior=p.tolist(),post=post.T.tolist(),
                evsi=evsi,post_value=postv,rob_post_value=rv,rob_evsi=rv-rb,fish=fish,smooth=smooth,var=var,mi=mi,fisher_kl=fkl,coinfo=co,mi_F=i1,mi_M=i2)
def scores(pre,model):
    return {str(op):summary(*dist(model,features(pre,op),op)) for op,_ in pre['targets']}
def choose(pre,model,policy):
    assert policy in POLICIES
    a=pre['incumbent'];ts=dict(pre['targets']);S=scores(pre,model)
    robust=policy in ('ROB0','ROB');key='rob' if robust else 'g'
    b=a;B=0.
    for op,m in sorted(ts.items(),key=lambda t:t[1]):
        v=S[str(op)][key]
        if v>B:B=v;b=m
    cs={}
    for op,m in ts.items():
        s=S[str(op)]
        V=s['rob_post_value'] if robust else max(0.,s['g'])+s['fish'] if policy=='FISH' else s['post_value']
        cs[str(op)]=V-B-LAM+(ETA*s['mi'] if policy=='EFE' else 0.)
    best=0;score=0.
    if policy not in ('NOBUY','ROB0'):
        for op in sorted(ts):
            v=cs[str(op)]
            if v>score:best=op;score=v
    return dict(policy=policy,op=best,nobuy=b,baseline=B,net=cs,beliefs=S)
def readout(pre,decision,receipt):
    op=decision['op'];a=pre['incumbent']
    if not op:return decision['nobuy'],None
    s=decision['beliefs'][str(op)];t=dict(pre['targets'])[op];v=receipt['allocation65']['steps'][-1][1];z=bin_z(v)
    g=s['rz'][z] if decision['policy']=='ROB' else s['gz'][z]
    return t if g>0 else a,z
