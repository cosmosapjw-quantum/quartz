"""I-projected O71 marginals and continuous shared-covariance observation channels."""
from plan73 import P
import sys,math,numpy as np
sys.path.insert(0,str(P));import joint72 as old
ATOMS=old.ATOMS;U=old.U;K=np.array(ATOMS)+4
LAT=np.column_stack((U[:,1:],np.all(U==0,axis=1).astype(float)))
BINS=np.rint(old.prev.old.U*4).astype(int)+4
POLICIES=('O71','C0','SINGLE','PAIR','DIFF','COMMON','RAW','JOINT')
A=np.array([[.5,.5],[.5,-.5]]);LAM=.002;TAU=.1
PROJ={'full':np.eye(2),'single':np.array([[1.,1.]]),'common':np.array([[1.,0.]]),'diff':np.array([[0.,1.]])}
def soft(z):
 v=np.exp(z-np.max(z,axis=-1,keepdims=True));return v/v.sum(axis=-1,keepdims=True)
def xvec(pre):return old.xvec(pre)
def predictions(pre,op):return old.predictions(pre,op)
def slack(a,b):
 x=np.cumsum(a);y=np.cumsum(b)
 return float(min(np.min(y[4:8]-x[:4]),np.min(x[4:8]-y[:4])))
def compatible(a,b):return slack(a,b)>=-1e-14
def couple(a,b,ref):
 a=np.asarray(a);b=np.asarray(b);ref=np.asarray(ref)
 s=slack(a,b)
 if not compatible(a,b):return None,dict(status='INFEASIBLE',slack=s,iterations=0,residual=None)
 assert np.min(a)>0 and np.min(b)>0 and np.min(ref)>0
 M=np.zeros((9,9));M[K[:,0],K[:,1]]=ref
 for i in range(1,1025):
  M*=(a/M.sum(1))[:,None];M*=(b/M.sum(0))[None,:]
  err=float(max(np.max(abs(M.sum(1)-a)),np.max(abs(M.sum(0)-b))))
  if err<=1e-12:
   p=M[K[:,0],K[:,1]]
   return p,dict(status='OK',slack=s,iterations=i,residual=err,kl=float(np.sum(p*np.log(p/ref))))
 return None,dict(status='CAP',slack=s,iterations=1024,residual=err)
def marginals(x,doc):
 md=doc['O71']['joint'];cf=np.asarray(md['coef']);off=np.asarray(md['offset']);temp=md['temperature']
 return [np.bincount(BINS,weights=soft((off+cf@np.asarray(x[i:i+33]))/temp),minlength=9) for i in (0,33)]
def posterior(p,z,mu,S):
 z=np.asarray(z);mu=np.asarray(mu);L=np.linalg.cholesky(S);w=np.linalg.solve(L,(z-mu).T).T
 l=-.5*np.sum(w*w,axis=1)-np.log(np.diag(L)).sum()-len(z)*.5*math.log(2*math.pi)
 m=np.log(p)+l;b=float(m.max());q=float(b+np.log(np.exp(m-b).sum()))
 return np.exp(m-q),q
def make_kernel(mu,S,n):
 L=np.linalg.cholesky(S);m=np.linalg.solve(L,np.asarray(mu).T).T
 z,w=np.polynomial.hermite.hermgauss(n);z=z*math.sqrt(2);w=w/math.sqrt(math.pi)
 if m.shape[1]==2:
  grid=np.array([(a,b) for a in z for b in z]);ww=np.outer(w,w).reshape(-1)
 else:grid=z[:,None];ww=w
 pts=(m[:,None,:]+grid[None,:,:]).reshape(-1,m.shape[1]);dist=pts[:,None,:]-m[None,:,:];logk=-.5*np.sum(dist*dist,axis=2);logk-=logk.max(1,keepdims=True)
 return np.exp(logk),logk,ww
def quad(p,k,b):
 W,logk,ww=k;q=W@p;post=W*p/q[:,None];mu=p@U;after=post@U;mass=np.repeat(p,len(ww))*np.tile(ww,61)
 assert abs(mass.sum()-1)<1e-10
 ev=float(mass@(after.max(1)-after[:,b]));dx=after-mu;cov=(dx.T*mass)@dx
 pi=soft(mu/TAU);H=(np.diag(pi)-np.outer(pi,pi))/TAU;fish=float(np.trace(H@cov)/2)
 smooth=float(mass@(TAU*np.logaddexp.reduce(after/TAU,axis=1))-TAU*np.logaddexp.reduce(mu/TAU))
 mi=float(mass@(np.sum(post*logk,axis=1)-np.log(q)))
 return dict(evsi=ev,mean=mu.tolist(),fish=fish,smooth=smooth,mi=mi,cov=cov.tolist(),martingale=float(np.max(abs(mass@after-mu))))
def model_params(m,x,mode):
 P=PROJ[mode]@np.diag(m['scale']);B=np.asarray(m['coef']);base=np.r_[1.,np.asarray(x)-m['center']]@B[:67]
 mu=(base+LAT@B[67:])@P.T;S=P@np.asarray(m['cov'])@P.T
 return mu,S
def signal(v,pred,kind,mode):
 v=np.asarray(v);pred=np.asarray(pred)[:len(v)]
 if kind=='RES':v=v-pred
 if mode=='single':return v[:1]
 return PROJ[mode]@A@v
# Fixed model identity and small cache for per-worker kernels. Models loaded once per worker.
_CACHE={}
def kernel(doc,op,kind,mode,n):
 key=(id(doc),op,kind,mode,n)
 if key not in _CACHE:
  m=doc['channels'][kind][str(op)];M=PROJ[mode]@np.diag(m['scale']);B=np.asarray(m['coef'])
  _CACHE[key]=(doc,make_kernel(LAT@B[67:]@M.T,M@np.asarray(m['cov'])@M.T,n))
 return _CACHE[key][1]
def opts(pol):
 if pol=='C0':return []
 if pol=='SINGLE':return [(o,'RES','single') for o in (5,6)]
 if pol=='JOINT':return [(5,'RES','single'),(6,'RES','single'),(7,'RES','full'),(8,'RES','full')]
 return [(o,'RAW' if pol=='RAW' else 'RES','diff' if pol=='DIFF' else 'common' if pol=='COMMON' else 'full') for o in (7,8)]
def decide(pre,doc,pol,n=9):
 z0=old.prev.decide(pre,doc['O71'],'NOBUY');m=z0['nobuy'];z=dict(policy=pol,op=0,chosen=m,fallback=True)
 if pol=='O71' or not pre['pair_ok']:return z
 x=xvec(pre);r,c=marginals(x,doc);p,info=couple(r,c,doc['reference'])
 z['projection']=info
 if p is None:return z
 ms=[pre['incumbent'],dict(pre['targets'])[5],dict(pre['targets'])[6]];b=ms.index(m);u=p@U;assert u.max()-u[b]<=1e-10
 z.update(fallback=False,prior=p.tolist(),mean=u.tolist(),beliefs={},net={})
 for op,kind,mode in opts(pol):
  s=quad(p,kernel(doc,op if op<7 else op-2,kind,mode,n),b)
  z['beliefs'][str(op)]=s;z['net'][str(op)]=s['evsi']-(1 if op<7 else 2)*LAM
 z['op']=max([0,*[i for i,k,m in opts(pol)]],key=lambda op:(z['net'].get(str(op),0.),-op))
 return z
def readout(pre,z,r,doc):
 op=z['op']
 if not op:return z['chosen'],None
 b=op if op<7 else op-2;kind,mode=next((k,m) for o,k,m in opts(z['policy']) if o==op)
 v=[t[1] for t in r['allocation65']['steps'][4:]];obs=signal(v,predictions(pre,b),kind,mode)
 mu,S=model_params(doc['channels'][kind][str(b)],xvec(pre),mode);post,ln=posterior(z['prior'],obs,mu,S);u=post@U
 ms=[pre['incumbent'],dict(pre['targets'])[5],dict(pre['targets'])[6]]
 i=max(range(3),key=lambda i:(u[i],i==0,-ms[i]))
 return ms[i],dict(signal=obs.tolist(),posterior=post.tolist(),mean=u.tolist(),log_density=ln)
