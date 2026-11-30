"""FRG conditional readout, with the acquisition policy frozen to SX2.
Joint covariance is for uncertain conditional means. Working Gaussian entropy
scores approximate the fitted posterior; no Student-t MGF is evaluated.
"""
from paths94 import *
import numpy as np
from math import sqrt,isfinite
from policy93 import features
from policy83 import predict
PRICE=.01
TOKENS=('CORE','FISH','INTERACTION','MEAN','NET_LCB','DIAG_LCB','ENTROPIC','WITNESS','TRANSFER','LOCAL')

def compile94(genes):
    s=dict(features='CORE',kind='MEAN',transfer=True,label='GEOM')
    for t in genes:
        if t not in TOKENS:raise ValueError(t)
        if t in ('CORE','FISH','INTERACTION'):s['features']=t
        elif t in ('MEAN','NET_LCB','DIAG_LCB','ENTROPIC','WITNESS'):s['kind']=t
        else:s['transfer']=t=='TRANSFER'
    return s

def effective_tokens(sp):
    return [sp['features'],sp['kind'],'TRANSFER' if sp['transfer'] else 'LOCAL']

def ids(sp):
    if sp['features']=='CORE':return list(range(13))+[18,19]
    if sp['features']=='FISH':return list(range(13))+[13,14,15,18,19]
    if sp['features']=='INTERACTION':return list(range(20))
    raise ValueError(sp)

def cell(x,sp):
    # Stage plus two observable bits: eight cells shared across BOTH stages.
    # No future payoff/cost appears in this decoder.
    if sp['features']=='CORE':bits=(x[4]>0,x[8]>0,x[1]==1.)
    elif sp['features']=='FISH':bits=(x[13]>0,x[15]>.1,x[1]==1.)
    else:bits=(x[16]>0,x[17]>0,x[1]==1.)
    return sum(int(v)<<i for i,v in enumerate(bits))

def net_score(mu,cov,kind,price=PRICE,kappa=1.,beta=2.):
    mu=np.asarray(mu,float);cov=np.asarray(cov,float)
    if mu.shape!=(2,) or cov.shape!=(2,2) or not np.isfinite(mu).all() or not np.isfinite(cov).all():raise ValueError('finite joint means/covariance required')
    if not np.allclose(cov,cov.T,atol=1e-10,rtol=0) or np.linalg.eigvalsh(cov).min() < -1e-9:raise ValueError('joint covariance not PSD')
    v=np.array([1.,-price]);mean=float(v@mu)
    jointvar=max(0.,float(v@cov@v));var=max(0.,float(v@np.diag(np.diag(cov))@v)) if kind=='DIAG_LCB' else jointvar
    score=mean if kind=='MEAN' else mean-beta*var/2 if kind=='ENTROPIC' else mean-kappa*sqrt(var)
    if kind not in ('MEAN','NET_LCB','DIAG_LCB','ENTROPIC'):raise ValueError(kind)
    return dict(gain=score,mean=mean,variance=var,joint_variance=jointvar,mean_payoff=float(mu[0]),mean_future_calls=float(mu[1]),cov_payoff_cost=float(cov[0,1]),kind=kind)

def binary_witness(A):
    A=np.asarray(A,float)
    if A.ndim!=2 or A.shape[1]>8 or not all(A.shape) or not np.isfinite(A).all():raise ValueError('finite L by <=8 common-law matrix required')
    m=A.shape[1];best=(0.,0,0);pick=0
    for mask in range(1<<m):
        p=np.array([(mask>>i)&1 for i in range(m)],float);u=float(np.min(A@p))
        key=(u,-mask.bit_count(),-mask)
        if key>best:best=key;pick=mask
    return dict(mask=pick,bits=[(pick>>i)&1 for i in range(m)],objective=best[0],policies=1<<m,vertices=len(A))

def gain(g,x,k):
    model=g['model'].get(str(k));sp=g['spec']
    if model is None:return dict(gain=0.,reason='unobserved_stage')
    if sp['kind']=='WITNESS':
        c=cell(x,sp);chosen=c in model['observed_cells'] and bool(model['bits'][c])
        return dict(gain=float(chosen),cell=c,model_objective=model['objective'],scope='finite common-family law set on supplied reached population')
    mu,cov=predict(model,[x[i] for i in ids(sp)])
    return net_score(mu,cov,sp['kind'])

def readout(name,g,s,seed,z,go,a):
    k=z['k'];prev=z['prev'];cur=z['base']
    eligible=not go and z['after'] and k in (1,2) and prev is not None and prev!=cur
    if not eligible:return int(a),None
    if prev not in s['safe'] or cur not in s['safe']:raise ValueError('unsafe readout action')
    x=features(s,seed,cur,prev);detail=gain(g,x,k);a1=prev if detail['gain']>0 else cur
    return int(a1),dict(detail,eligible=True,previous=prev,current=cur,chosen=a1,stage=k)
