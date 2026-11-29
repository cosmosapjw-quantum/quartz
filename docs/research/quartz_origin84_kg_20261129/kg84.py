"""Fixed-support correlated Gaussian acquisition, exact 1D envelope integration."""
from paths84 import D
import numpy as np,math,collections
from action83 import pool,feature,snapshot
from policy83 import vector,predict,train,GROUPS,context_vector
PRICE=.01
def normal_cdf(x):return .5*math.erfc(-x/math.sqrt(2))
def normal_pdf(x):return math.exp(-.5*x*x)/math.sqrt(2*math.pi)
def kg(mu,d):
 # Center values to avoid cancellation. Equal slopes keep largest intercept.
 m=max(mu);lines=sorted((float(b),float(a-m)) for a,b in zip(mu,d))
 hull=[];starts=[]
 for b,a in lines:
  if hull and b==hull[-1][0]:
   if a<=hull[-1][1]:continue
   hull.pop();starts.pop()
  while hull:
   c=(hull[-1][1]-a)/(b-hull[-1][0])
   if c>starts[-1]:break
   hull.pop();starts.pop()
  starts.append(c if hull else -math.inf);hull.append((b,a))
 q=0.
 for i,(b,a) in enumerate(hull):
  l=starts[i];u=starts[i+1] if i+1<len(hull) else math.inf
  q+=a*(normal_cdf(u)-normal_cdf(l))+b*(normal_pdf(l)-normal_pdf(u))
 return max(0.,q)
def projected(model,pre,base,seed,ids,diag=False,resid=1.):
 x=np.asarray([vector(feature(pre,base,a,seed,0),model['groups']) if a!=base['anchor'] else [0.]*len(model['M']) for a in ids])
 v=np.array([1.,-PRICE])*model['scale']
 mu=x@np.asarray(model['M'])@v;S=float(v@np.asarray(model['Sigma'])@v)
 K=S*(x@np.asarray(model['P'])@x.T)
 for i,a in enumerate(ids):
  if a!=base['anchor']:K[i,i]+=S*resid
 if diag:K=np.diag(np.diag(K))
 return mu,K
def qvalue(pre,a):
 es={m:(n,w) for m,n,w,p in pre['edges']};bd={m:(l,u) for m,l,u in pre['bounds']};n,w=es[a];l,u=bd[a]
 return max(l,min(u,w/n if n else 0.))
def obsfeature(pre,base,a):
 n,w,p=next((n,w,p) for m,n,w,p in pre['edges'] if m==a)
 return [1.,qvalue(pre,a)-qvalue(pre,base['anchor']),n/4.,p,len(pre['history'])/49,base['features']['JSD']]
def observation(pre,post,a):return qvalue(post,a)-qvalue(pre,a)
def fit_observation(rows):
 X=[];y=[];w=[];ct=collections.Counter(r['family'] for r in rows if r['targets'])
 for r in rows:
  if not r['targets']:continue
  for a,t in r['targets'].items():
   z=r['labels'][a]['z'];u=z[0]-PRICE*z[1]
   X.append(obsfeature(r['pre'],r['base'],int(a))+[u]);y.append(t['obs']);w.append(1/(ct[r['family']]*len(r['targets'])))
 assert X
 X=np.array(X);y=np.array(y);w=np.array(w);L=2*np.eye(X.shape[1])+X.T@(w[:,None]*X)
 a=np.linalg.solve(L,X.T@(w*y));err=y-X@a
 var=(1e-2+sum(w*err**2))/(2+w.sum())
 return dict(intercept=a[:-1].tolist(),beta=float(a[-1]),noise=float(max(var,1e-4)),n=len(y),weight=float(w.sum()),rmse=float(np.sqrt(np.mean(err**2))))
def evidence(model,obs,pre,base,seed,kind='CORR',scale=1.,resid=1.,poolkind='UNION',epistemic=0.):
 ids=pool(pre,base['anchor'],poolkind)
 mu,K=projected(model,pre,base,seed,ids,kind=='DIAG',resid);beta=obs['beta'];r=obs['noise'];best=None;values={}
 for i,a in enumerate(ids):
  if a==base['anchor']:continue
  den=beta**2*K[i,i]+r;d=beta*K[:,i]/math.sqrt(den);gain=kg(mu,d)
  mi=.5*math.log1p(beta**2*K[i,i]/r)
  net=scale*gain+epistemic*mi-4*PRICE
  values[str(a)]=dict(kg=gain,mi=mi,net=net)
  if best is None or (round(net,12),-a)>(round(best[0],12),-best[1]):best=(net,a)
 return ids,mu,K,(best[1] if best and best[0]>0 else None),values
def updated(mu,K,ids,a,obs,pre,base,post):
 i=ids.index(a);beta=obs['beta'];bias=float(np.dot(obsfeature(pre,base,a),obs['intercept']))
 y=observation(pre,post,a);den=beta**2*K[i,i]+obs['noise'];z=mu+beta*K[:,i]/den*(y-bias-beta*mu[i])
 return z
def argmax(ids,mu,anchor):return min(ids,key=lambda a:(-round(float(mu[ids.index(a)]),12),a!=anchor,a))
