"""Target-local vector Gaussian channel and direct residual-regression alternative.
Each fidelity has its own empirical model; no independence assumption across nested views.
"""
from paths85 import D
from kg84 import kg,projected,obsfeature,argmax,PRICE
from sensors85 import vector as evidence_vector,FID
import numpy as np,math,collections as C
def weighted_regression(X,Y,w,ridge=2.):
 X=np.asarray(X,float);Y=np.asarray(Y,float);w=np.asarray(w,float)
 return np.linalg.solve(ridge*np.eye(X.shape[1])+X.T@(w[:,None]*X),X.T@(w[:,None]*Y))
def fit_channel(rows,k,kind,method):
 X=[];U=[];Y=[];w=[]
 ct=C.Counter(r['family'] for r in rows if r.get('targets'));seen=set()
 for r in rows:
  for a,t in r.get('targets',{}).items():
   key=(r['seed'],tuple(map(tuple,r['board'])),a,r['anchor'])
   if key in seen:continue
   seen.add(key);z=r['labels'][a]['z'];u=z[0]-PRICE*z[1]
   X.append(obsfeature(r['pre'],r['base'],int(a)));U.append(u);Y.append(evidence_vector(t['trace'],k,kind));w.append(1/(ct[r['family']]*len(r['targets'])))
 X=np.asarray(X,float);Y=np.asarray(Y,float);U=np.asarray(U,float);w=np.asarray(w,float)
 # Separate ridge prior for nuisance regression and physical slope.
 # Covariance regularization: .01 I, family-weighted effective observations.
 if method=='FORWARD':
  Z=np.column_stack([X,U]);A=weighted_regression(Z,Y,w);b=A[:-1];h=A[-1];E=Y-Z@A
  R=(.01*np.eye(Y.shape[1])+E.T@(w[:,None]*E))/(2+w.sum())
 elif method=='JOINT':
  Z=np.column_stack([U,Y]);A=weighted_regression(X,Z,w);E=Z-X@A
  S=(.01*np.eye(Z.shape[1])+E.T@(w[:,None]*E))/(2+w.sum())
  h=S[0,1:]/S[0,0];b=A[:,1:]-np.outer(A[:,0],h);R=S[1:,1:]-np.outer(S[1:,0],S[0,1:])/S[0,0]
 else:raise ValueError(method)
 R=(R+R.T)/2
 assert np.linalg.eigvalsh(R).min()>0
 v=np.linalg.solve(R,h);j=float(h@v);assert j>=0
 # Reverse residual regression is a predictive diagnostic, not an independent channel.
 Au=weighted_regression(X,U[:,None],w).ravel();Auy=weighted_regression(np.column_stack([X,Y]),U[:,None],w).ravel()
 return dict(b=b.tolist(),h=h.tolist(),R=R.tolist(),v=v.tolist(),J=j,kind=kind,method=method,k=k,n=len(X),weight=float(w.sum()),reverse_pre=Au.tolist(),reverse_full=Auy.tolist())
def posterior_update(mu,K,i,ch,x,y):
 j=ch['J'];z=float(np.asarray(ch['v'])@(np.asarray(y)-np.asarray(x)@np.asarray(ch['b'])))
 return mu+K[:,i]*(z-j*mu[i])/(1+j*K[i,i])
def decide(model,channels,pre,base,seed,spec):
 from action83 import pool
 ids=pool(pre,base['anchor'],spec['pool']);mu,K=projected(model,pre,base,seed,ids,spec['op']=='DIAG')
 op=spec['op'];vals={};best=None
 if op=='FREE':return ids,mu,K,None,{}
 for i,a in enumerate(ids):
  if a==base['anchor']:continue
  for k in spec['fids']:
   ch=channels[str(k)];j=ch['J'];den=1+j*K[i,i];d=K[:,i]*math.sqrt(j/den);g=kg(mu,d);mi=.5*math.log(den)
   net=(.01*mi if op=='MI' else g)-k*PRICE
   if op=='FEP':net=g+.01*mi-k*PRICE
   vals[f'{a}:{k}']=[g,mi,net]
   # force modes always charge same actual fidelity; tie prefers cheaper and smaller action.
   score=(round(net,12),-k,-a)
   if best is None or score>best[0]:best=(score,a,k,net)
 t=(best[1],best[2]) if best and (best[3]>0 or op=='FORCE') else None
 return ids,mu,K,t,vals
def update(mu,K,ids,a,k,ch,pre,base,tr):
 x=obsfeature(pre,base,a);y=evidence_vector(tr,k,ch['kind'])
 return posterior_update(np.asarray(mu),np.asarray(K),ids.index(a),ch,x,y)
def diagnostic(ch,rows):
 pre=[];full=[];err=[];ws=[]
 ct=C.Counter(r['family'] for r in rows if r.get('targets'))
 for r in rows:
  for a,t in r.get('targets',{}).items():
   y=evidence_vector(t['trace'],ch['k'],ch['kind']);x=obsfeature(r['pre'],r['base'],int(a));z=r['labels'][a]['z'];u=z[0]-PRICE*z[1]
   p=float(np.asarray(x)@ch['reverse_pre']);q=float(np.asarray(x+y)@ch['reverse_full']);pre.append((p-u)**2);full.append((q-u)**2)
   err.append(float(np.mean((np.asarray(y)-np.asarray(x)@np.asarray(ch['b'])-np.asarray(ch['h'])*u)**2)))
   ws.append(1/(ct[r['family']]*len(r['targets'])))
 return dict(n=len(pre),pre_rmse=float(np.sqrt(np.average(pre,weights=ws))),full_rmse=float(np.sqrt(np.average(full,weights=ws))),sensor_rmse=float(np.sqrt(np.average(err,weights=ws))))
