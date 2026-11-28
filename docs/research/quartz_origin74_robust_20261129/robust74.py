"""Fixed-prior, Gaussian/t4/contamination conditional density and paid recourse."""
from plan74 import P
import sys,math,numpy as np
from statistics import NormalDist
sys.path.insert(0,str(P));import entropic73 as old
ATOMS=old.ATOMS;U=old.U;LAT=old.LAT
POLICIES=('C0','O73','GAUSS','STUDENT','MIX','MIX1','MIXPAIR','ABSTAIN')
LAM=.002;NU=4.;TAU=.1
PROJ=old.PROJ
def logpdf(z,mu,S,kind):
 z=np.asarray(z);mu=np.asarray(mu);d=z.shape[-1];C=np.linalg.cholesky(S);dx=z-mu
 # shape broadcasting on the last coordinate
 x=np.linalg.solve(C,dx.reshape(-1,d).T).T.reshape(dx.shape);r=np.sum(x*x,axis=-1);ld=np.log(np.diag(C)).sum()
 if kind=='GAUSS':return -.5*r-ld-d*.5*math.log(2*math.pi)
 assert kind=='STUDENT'
 return math.lgamma((NU+d)/2)-math.lgamma(NU/2)-d*.5*math.log(NU*math.pi)-ld-(NU+d)/2*np.log1p(r/NU)
def density(z,mu,S,H,e,kind,base=None):
 # z (...,1,d) and mu (61,d), base (...,d). Background latent independent.
 if kind!='MIX':return logpdf(z,mu,S,kind),None
 if base is None:base=np.zeros(mu.shape[-1])
 g=logpdf(z,mu,S,'GAUSS')+math.log1p(-e);h=logpdf(z,base,H,'STUDENT')+math.log(e)
 return np.logaddexp(g,h),g
def posterior(p,z,mu,S,H,e,kind,base=None):
 l,g=density(z,mu,S,H,e,kind,base);l=np.asarray(l);u=np.log(p)+l;c=u.max();ln=float(c+np.log(np.exp(u-c).sum()))
 post=np.exp(u-ln);rho=1. if g is None else float(np.sum(np.exp(np.log(p)+g-ln)))
 return post,ln,rho
def fit_epsilon(lg,lh,w,n):
 def deriv(e):
  resp=np.exp(lh+math.log(e)-np.logaddexp(lg+math.log1p(-e),lh+math.log(e)))
  return float(w@(resp-e)/(e*(1-e))+.5/n*(1/e-1/(1-e)))
 a,b=1e-12,1-1e-12;assert deriv(a)>0 and deriv(b)<0
 for _ in range(64):
  m=(a+b)/2
  if deriv(m)>0:a=m
  else:b=m
 e=(a+b)/2;return e,deriv(e)
def grid(n,d,kind):
 x,w=np.polynomial.legendre.leggauss(n);u=(x+1)/2;w=w/2
 if d==2:
  r=np.sqrt(-2*np.log1p(-u)) if kind=='GAUSS' else np.sqrt(NU*np.expm1(-2/NU*np.log1p(-u)))
  theta=(np.arange(2*n)+.5)*math.pi/n
  z=(r[:,None,None]*np.stack((np.cos(theta),np.sin(theta)),axis=1)[None,:,:]).reshape(-1,2);ww=np.repeat(w/(2*n),2*n)
 else:
  assert d==1
  if kind=='GAUSS':r=np.array([NormalDist().inv_cdf((1+v)/2) for v in u])
  else:
   a=np.zeros(n);b=np.ones(n)
   for _ in range(56):
    m=(a+b)/2;s=1.5*m-.5*m**3
    a=np.where(s<u,m,a);b=np.where(s>=u,m,b)
   t=(a+b)/2;r=2*t/np.sqrt(1-t*t)
  z=np.r_[r,-r][:,None];ww=np.r_[w,w]/2
 assert abs(ww.sum()-1)<1e-13;return z,ww
def make_kernel(mu,S,H,e,kind,n):
 # Work in core-whitened coordinates to retain narrow axis resolution.
 C=np.linalg.cholesky(S);m=np.linalg.solve(C,mu.T).T;J=np.linalg.solve(C,H);J=np.linalg.solve(C,J.T).T
 k='STUDENT' if kind=='STUDENT' else 'GAUSS';z,w=grid(n,m.shape[1],k)
 pts=(m[:,None,:]+z[None,:,:]).reshape(-1,m.shape[1])
 if kind=='MIX':
  q,v=grid(n,m.shape[1],'STUDENT');q=q@np.linalg.cholesky(J).T;pts=np.vstack((pts,q));v=v*e;w=w*(1-e)
 else:v=None
 logk,g=density(pts[:,None,:],m,np.eye(m.shape[1]),J,e,kind)
 a=np.max(logk,axis=1,keepdims=True);lk=logk-a;W=np.exp(lk)
 # All WlogW products defined via finite log density. G for reliability.
 return dict(W=W,WL=W*lk,G=None if g is None else np.exp(g-a),w=w,v=v)
def summary(p,k,b,abstain=False):
 W,WL,G,w,v=(k[s] for s in ('W','WL','G','w','v'))
 p=np.asarray(p);q=W@p;u=(W@(p[:,None]*U))/q[:,None];mu=p@U;mass=np.repeat(p,len(w))*np.tile(w,len(p))
 if v is not None:mass=np.r_[mass,v]
 assert abs(mass.sum()-1)<1e-10
 rho=np.ones(len(q)) if G is None else (G@p)/q
 gain=u.max(1)-u[:,b];ev=float(mass@(gain*(rho>.5) if abstain else gain));dx=u-mu;cov=(dx.T*mass)@dx
 pi=old.soft(mu/TAU);H=(np.diag(pi)-np.outer(pi,pi))/TAU
 return dict(evsi=ev,mean=mu.tolist(),fish=float(np.trace(H@cov)/2),smooth=float(mass@(TAU*np.logaddexp.reduce(u/TAU,axis=1))-TAU*np.logaddexp.reduce(mu/TAU)),mi=float(mass@((WL@p)/q-np.log(q))),martingale=float(np.max(abs(mass@u-mu))),reliability_mean=float(mass@rho),reliability_low=float(mass@(rho<=.5)),cov=cov.tolist())
def params(m,x,mode):
 P=PROJ[mode]@np.diag(m['scale']);B=np.asarray(m['coef']);base=np.r_[1.,np.asarray(x)-m['center']]@B[:67]@P.T
 mu=base+LAT@B[67:]@P.T;S=P@np.asarray(m['cov'])@P.T;H=PROJ[mode]@np.asarray(m['background'])@PROJ[mode].T
 return mu,S,H,base
_CACHE={}
def kernel(doc,op,mode,kind,n):
 key=(id(doc),op,mode,kind,n)
 if key not in _CACHE:
  m=doc['channels'][str(op)];P=PROJ[mode]@np.diag(m['scale']);B=np.asarray(m['coef']);S=P@np.asarray(m['cov'])@P.T;H=PROJ[mode]@np.asarray(m['background'])@PROJ[mode].T
  _CACHE[key]=(doc,make_kernel(LAT@B[67:]@P.T,S,H,m['epsilon'],kind,n))
 return _CACHE[key][1]
def opts(pol):
 if pol in ('MIX1',):return (5,6)
 if pol in ('MIXPAIR',):return (7,8)
 return (5,6,7,8)
def kindof(pol):return pol if pol in ('GAUSS','STUDENT') else 'MIX'
def decide(pre,doc,pol,n=12):
 if pol in ('C0','O73'):
  z=old.decide(pre,doc['O73'],'C0' if pol=='C0' else 'JOINT');z['policy']=pol;return z
 z=old.decide(pre,doc['O73'],'C0');z['policy']=pol
 if z['fallback']:return z
 p=np.asarray(z['prior']);ms=[pre['incumbent'],dict(pre['targets'])[5],dict(pre['targets'])[6]];b=ms.index(z['chosen']);kind=kindof(pol)
 for op in opts(pol):
  k=kernel(doc,op if op<7 else op-2,'single' if op<7 else 'full',kind,n)
  s=summary(p,k,b,pol=='ABSTAIN');z['beliefs'][str(op)]=s;z['net'][str(op)]=s['evsi']-(1 if op<7 else 2)*LAM
 z['op']=max([0,*opts(pol)],key=lambda o:(z['net'].get(str(o),0.),-o))
 return z
def readout(pre,z,r,doc):
 pol=z['policy'];op=z['op']
 if not op:return z['chosen'],None
 if pol=='O73':return old.readout(pre,dict(z,policy='JOINT'),r,doc['O73'])
 b=op if op<7 else op-2;mode='single' if op<7 else 'full';v=[t[1] for t in r['allocation65']['steps'][4:]];obs=old.signal(v,old.predictions(pre,b),'RES',mode)
 m=doc['channels'][str(b)];mu,S,H,base=params(m,old.xvec(pre),mode);post,ln,rho=posterior(z['prior'],obs,mu,S,H,m['epsilon'],kindof(pol),base);u=post@U
 ms=[pre['incumbent'],dict(pre['targets'])[5],dict(pre['targets'])[6]];i=max(range(3),key=lambda i:(u[i],i==0,-ms[i]))
 reject=pol=='ABSTAIN' and rho<=.5
 return z['chosen'] if reject else ms[i],dict(signal=obs.tolist(),posterior=post.tolist(),mean=u.tolist(),log_density=ln,reliability=rho,abstained=reject)
