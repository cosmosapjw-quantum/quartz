"""Weighted matrix-normal / inverse-Wishart joint action value model.
Costs normalized by 16 only for conditioning; output is physical NN calls.
"""
from paths83 import D
from action83 import pool,feature
import numpy as np,math,collections
GROUPS=('CORE','INFO','GEOMETRY','SEED')
TOKENS=('VISIT','PRIOR','GEOMPOOL','UNION','INFO','GEOMETRY','SEED','MEAN','LCB','SAFE','FREE','PAID','ADAPT')
def compile_genes(g):
 if not g or any(x not in TOKENS for x in g):raise ValueError(g)
 z=dict(pool='UNION',groups=['CORE'],gate='MEAN',buy='FREE')
 for x in g:
  if x in ('VISIT','PRIOR','GEOMPOOL','UNION'):z['pool']=x
  elif x in ('MEAN','LCB','SAFE'):z['gate']=x
  elif x in ('FREE','PAID','ADAPT'):z['buy']=x
  else:z['groups'].append(x)
 z['groups']=[x for x in GROUPS if x in z['groups']]
 return z
def vector(f,groups):return [x for g in groups for x in f[g]]
def fit(rows,groups):
 assert rows
 X=np.asarray([x for x,z,w in rows],float);Y=np.asarray([z for x,z,w in rows],float)/[1.,16.];w=np.asarray([w for x,z,w in rows],float)
 assert X.ndim==2 and Y.shape==(len(X),2) and np.all(w>0) and np.isfinite(X).all() and np.isfinite(Y).all()
 L=np.eye(X.shape[1])*2+X.T@(w[:,None]*X);P=np.linalg.solve(L,np.eye(len(L)))
 M=np.linalg.solve(L,X.T@(w[:,None]*Y));R=Y-X@M
 Psi=np.eye(2)+R.T@(w[:,None]*R)+2*M.T@M
 Sigma=Psi/(5+w.sum()-3)
 assert np.linalg.eigvalsh(Sigma).min()>0
 return dict(groups=groups,M=M.tolist(),P=P.tolist(),Sigma=Sigma.tolist(),weight=float(w.sum()),n=len(X),scale=[1,16])
def predict(model,x):
 x=np.asarray(x);M=np.asarray(model['M']);P=np.asarray(model['P']);S=np.asarray(model['Sigma']);scale=np.asarray(model['scale'])
 mu=(x@M)*scale;cov=max(0.,float(x@P@x))*S*np.outer(scale,scale)
 return mu.tolist(),cov.tolist()
def train(rows,groups):
 # One root/action target, two views (pre/paid). Normalize total likelihood weight by family.
 ct=collections.Counter(r['family'] for r in rows if r['labels'])
 out=[]
 for r in rows:
  if not r['labels']:continue
  w=1/(ct[r['family']]*len(r['labels'])*2)
  for v in r['labels'].values():
   for f in v['features']:out.append((vector(f,groups),v['z'],w))
 return fit(out,groups)
def key(groups):return '+'.join(groups)
def score(model,pre,base,a,seed,stage,spec,price):
 if a==base['anchor']:return 0.
 x=vector(feature(pre,base,a,seed,stage),spec['groups']);mu,cov=predict(model,x)
 v=np.array([1.,-price]);var=max(0.,float(v@np.array(cov)@v));gain=float(v@mu)
 if spec['gate']=='SAFE' and mu[0]<0:return -1e9
 return gain-(math.sqrt(var) if spec['gate'] in ('LCB','SAFE') else 0.)
def choose_action(model,pre,base,seed,stage,spec,price=.01):
 a0=base['anchor'];aa=pool(pre,a0,spec['pool'])
 return min(aa,key=lambda a:(-round(score(model,pre,base,a,seed,stage,spec,price),12),a!=a0,a))
def context_vector(pre,base,seed):
 return [1.,len(pre['history'])/49,len(pre['safe'])/49,*[base['features'][k] for k in ('JSD','SUSC','GAP','PREC','GEOM')],float(seed==41),float(seed==211)]
def fit_buy(rows,values):
 # regularized regression of out-of-fold actual paid-free full utility, with family weights
 X=np.asarray([context_vector(r['pre'],r['base'],r['seed']) for r in rows]);y=np.asarray(values)
 ct=collections.Counter(r['family'] for r in rows);w=np.asarray([1/ct[r['family']] for r in rows])
 L=4*np.eye(X.shape[1])+X.T@(w[:,None]*X);M=np.linalg.solve(L,X.T@(w*y))
 return M.tolist()
def buy(model,pre,base,seed,spec):
 if spec['buy']=='PAID':return True
 if spec['buy']=='FREE':return False
 return float(np.dot(context_vector(pre,base,seed),model['acquire']))>0.
