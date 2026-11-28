"""Finite 3-action shared-anchor belief; coherent pair-channel marginals."""
from plan72 import P
import sys,numpy as np,math
sys.path.insert(0,str(P));import channel71 as prev
old=prev.old
ATOMS=[(a,b) for a in range(-4,5) for b in range(-4,5) if abs(a-b)<=4]
U=np.array([(0,a/4,b/4) for a,b in ATOMS],dtype=float)
LAT=np.column_stack((np.ones(61),U[:,1],U[:,2],np.all(U==0,axis=1).astype(float)))
POLICIES=('O71','J0','SINGLE','PAIR','DIFF','COMMON','RAW','JOINT')
LAM=.002;TAU=.1
def soft(z):
 e=np.exp(z-np.max(z,axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def xvec(pre):
 return np.array(old.features(pre,5)+old.features(pre,6),dtype=float)
def predictions(pre,op):
 a=pre['incumbent'];b=dict(pre['targets'])[op];es={m:(n,w,p) for m,n,w,p in pre['edges']};bd={m:(l,u) for m,l,u in pre['bounds']}
 def q(m):
  n,w,p=es[m];l,u=bd[m];return max(l,min(u,w/n)) if n else None
 qa=q(a);assert qa is not None;qb=q(b);return [qa if qb is None else qb,qa]
def bins(v,q,kind):
 u=[(x-y)/2 for x,y in zip(v,q)] if kind=='RES' else v
 return [0 if a< -1/3 else 2 if a>1/3 else 1 for a in u]
def basis(x,center):
 y=np.concatenate(([1.],np.asarray(x)-np.asarray(center)));return (LAT[:,:,None]*y[None,None,:]).reshape(61,-1)
def prior(md,x):
 return soft((np.asarray(md['offset'])+np.asarray(md['coef'])@x)/md['temperature'])
def likelihood(md,x,op,kind):
 m=md['channels'][kind][str(op)]
 return soft(np.asarray(m['offset'])+basis(x,m['center'])@np.asarray(m['coef']).T)
def category(z,kind):
 a,b=z
 return a if kind=='single' else a-b+2 if kind=='diff' else a+b if kind=='common' else 3*a+b
def compress(L,kind):
 k={'single':3,'diff':5,'common':5,'full':9}[kind]
 M=np.zeros((len(L),k))
 for a in range(3):
  for b in range(3):M[:,category((a,b),kind)]+=L[:,a*3+b]
 return M
def summary(p,L):
 q=p@L;post=p[:,None]*L/q;mu=p@U;after=post.T@U
 assert np.max(abs(q@after-mu))<1e-11
 evsi=float(q@after.max(1)-mu.max());assert evsi>=-1e-12
 dx=after-mu;cov=(dx.T*q)@dx;pi=soft(mu/TAU);h=(np.diag(pi)-np.outer(pi,pi))/TAU
 fish=float(np.trace(h@cov)/2)
 def F(a):return float(TAU*np.logaddexp.reduce(np.asarray(a)/TAU))
 smooth=float(q@np.array([F(a) for a in after])-F(mu))
 mi=float(np.sum(p[:,None]*L*np.log(L/q)))
 return dict(mean=mu.tolist(),after=after.tolist(),q=q.tolist(),evsi=max(0,evsi),fish=fish,smooth=smooth,mi=mi,cov=cov.tolist())
def decide(pre,doc,pol):
 if pol=='O71' or not pre['pair_ok']:
  q=prev.decide(pre,doc['O71'],'NOBUY')
  return dict(policy=pol,op=0,chosen=q['nobuy'],fallback=True)
 md=doc['joint'];x=xvec(pre);p=prior(md,x);ms=[pre['incumbent'],dict(pre['targets'])[5],dict(pre['targets'])[6]]
 def pick(u):return max(range(3),key=lambda i:(u[i],i==0,-ms[i]))
 mu=p@U;idx=pick(mu)
 z=dict(policy=pol,op=0,chosen=ms[idx],fallback=False,mean=mu.tolist(),beliefs={},net={})
 if pol=='J0':return z
 ops=(5,6) if pol=='SINGLE' else (5,6,7,8) if pol=='JOINT' else (7,8)
 Ls={}
 for op in ops:
  b=op if op<7 else op-2;raw='RAW' if pol=='RAW' else 'RES'
  if (raw,b) not in Ls:Ls[raw,b]=likelihood(md,x,b,raw)
  mode='single' if op<7 else 'diff' if pol=='DIFF' else 'common' if pol=='COMMON' else 'full'
  s=summary(p,compress(Ls[raw,b],mode));cost=1 if op<7 else 2
  z['beliefs'][str(op)]=s;z['net'][str(op)]=s['evsi']-cost*LAM
 best=max([0,*ops],key=lambda op:(z['net'].get(str(op),0.),-op));z['op']=best;return z
def readout(pre,z,r):
 op=z['op']
 if not op:return z['chosen'],None
 b=op if op<7 else op-2;vv=[x[1] for x in r['allocation65']['steps'][4:]]
 raw='RAW' if z['policy']=='RAW' else 'RES';mode='single' if op<7 else 'diff' if z['policy']=='DIFF' else 'common' if z['policy']=='COMMON' else 'full'
 zz=bins(vv,predictions(pre,b),raw)
 k=zz[0] if op<7 else category(zz,mode)
 ms=[pre['incumbent'],dict(pre['targets'])[5],dict(pre['targets'])[6]];u=z['beliefs'][str(op)]['after'][k]
 return ms[max(range(3),key=lambda i:(u[i],i==0,-ms[i]))],k
