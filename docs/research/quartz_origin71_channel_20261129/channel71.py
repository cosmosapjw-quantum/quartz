"""Conditional channel, fixed latent classes and explicit computational message cuts."""
from plan71 import P
import sys,math,numpy as np
sys.path.insert(0,str(P));import gvoc70 as old
DVAL=old.DVAL
U=DVAL.mean(axis=1)
LAT=np.column_stack((np.ones(25),U,(DVAL[:,0]-DVAL[:,1])/2,np.all(DVAL==0,axis=1).astype(float)))
LAM=.002
POLICIES=('O70','NOBUY','POOL','COND','CUTG','CUTS','ROB0','ROB')
def basis(x,center,kind='COND'):
    y=np.asarray(x,dtype=float)-np.asarray(center,dtype=float);assert y.shape==(33,)
    s=y[2:12].copy();g=y[12:33].copy()
    cross=y[7]*y[[26,29,32]]
    if kind=='CUTG':g[:]=0;cross[:]=0
    elif kind=='CUTS':s[:]=0;cross[:]=0
    else:assert kind=='COND'
    v=np.concatenate((s,g,cross));return (LAT[:,:,None]*v[None,None,:]).reshape(25,136)
def soft(z):
    e=np.exp(z-z.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def likelihood(model,x,op,kind):
    L=np.asarray(model['channel'][str(op)])
    if kind=='POOL':return L
    return soft(np.log(L)+basis(x,model['center'][str(op)],kind)@np.asarray(model['channel_coef']).T)
def dist(model,x,op,kind):
    p=old.soft((np.asarray(model['offset'])+np.asarray(model['coef'])@np.asarray(x))/model['temperature'])
    return p,likelihood(model,x,op,kind)
def partition_diagnostic(p,L,M):
    p=np.asarray(p);L=np.asarray(L);M=np.asarray(M)
    J=p[:,None]*L;K=p[:,None]*M;q=J.sum(0);r=K.sum(0);P=J/q;R=K/r
    j=float(np.sum(J*np.log(J/K)));obs=float(np.sum(q*np.log(q/r)));post=float(np.sum(J*np.log(P/R)))
    g=P.T@U;h=R.T@U
    regret=float(q@(np.maximum(g,0)-(h>0)*g));bound=float(np.sqrt(max(0,2*post)))
    assert abs(j-obs-post)<1e-12 and regret<=bound+1e-12
    return dict(joint_kl=j,observation_kl=obs,posterior_kl=post,chain_residual=j-obs-post,model_regret=regret,regret_bound=bound)
def features(pre,op):return old.features(pre,op)
def decide(pre,doc,pol):
    if pol=='O70':
        z=old.choose(pre,doc['O70'],'BAYES');z['policy']='O70';return z
    assert pol in POLICIES
    model=doc['joint'];kind='POOL' if pol=='POOL' else pol if pol in ('CUTG','CUTS') else 'COND'
    robust=pol in ('ROB0','ROB');key='rob' if robust else 'g'
    a=pre['incumbent'];ts=dict(pre['targets'])
    S={str(op):old.summary(*dist(model,features(pre,op),op,kind)) for op,m in ts.items()}
    B=0.;b=a
    for op,m in sorted(ts.items(),key=lambda v:v[1]):
        if S[str(op)][key]>B:B=S[str(op)][key];b=m
    cs={str(op):(S[str(op)]['rob_post_value'] if robust else S[str(op)]['post_value'])-B-LAM for op in ts}
    op=0;v=0.
    if pol not in ('NOBUY','ROB0'):
        for k in sorted(ts):
            if cs[str(k)]>v:op=k;v=cs[str(k)]
    return dict(policy=pol,op=op,nobuy=b,baseline=B,net=cs,beliefs=S)
def readout(pre,z,r):return old.readout(pre,z,r)
