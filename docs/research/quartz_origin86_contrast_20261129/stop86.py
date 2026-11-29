"""Paired evidence readout and bounded policy improvement.
Every fitted stop/continue/purchase target uses actual terminal continuations.
"""
from pair86 import free,pair_features,contrast_kg,observe
from kg84 import PRICE
from policy83 import fit,predict,GROUPS
import numpy as np,collections as C,math
def label(r,a):
 return np.array([0.,0.]) if a==r['anchor'] else np.array(r['labels'][str(a)]['z'],float)
def utility(z):return float(z[0]-PRICE*z[1])
def flatten(rs):
 out=[]
 for r in rs:
  f,ids,mu,K=free(r['pre'],r['base'],r['seed']);assert f==r['free']
  for a,v in r['pairs'].items():
   b=int(a);i=ids.index(f);j=ids.index(b);s=max(0.,float(K[i,i]+K[j,j]-2*K[i,j]))
   out.append(dict(family=r['family'],seed=r['seed'],geometry=r['geometry'],f=f,b=b,features=pair_features(r['pre'],r['base'],r['seed'],f,b),trace=v['trace'],z=(label(r,b)-label(r,f)).tolist(),mean=float(mu[j]-mu[i]),variance=s,diagonal=float(K[i,i]+K[j,j])))
 return out
def from_pre(pre,base,seed,f,b,ids,mu,K):
 i=ids.index(f);j=ids.index(b)
 return dict(f=f,b=b,features=pair_features(pre,base,seed,f,b),mean=float(mu[j]-mu[i]),variance=max(0.,float(K[i,i]+K[j,j]-2*K[i,j])),diagonal=float(K[i,i]+K[j,j]),trace={})
def sensor(row,k,kind):
 y=row['trace'][str(k)]['y']
 return y[:1] if kind=='Q' else y[:9] if kind=='DIFF' else y
def xvec(r,k,spec):
 x=[v for g in spec['groups'] for v in r['features'][g]]
 return x+(sensor(r,k,spec['sensor']) if k else [])
def weights(rs):
 c=C.Counter(r['family'] for r in rs);return [1/c[r['family']] for r in rs]
def fit_joint(rs,k,spec,ys):
 if not rs:return None
 return fit([(xvec(r,k,spec),y,w) for r,y,w in zip(rs,ys,weights(rs))],spec['groups'])
def predict_joint(mod,x):
 return predict(mod,x) if mod else ([0.,0.],[[0.,0.],[0.,0.]])
def score(mod,x,risk=False):
 if mod is None:return 0.
 mu,K=predict_joint(mod,x);v=np.array([1.,-PRICE]);var=max(0.,float(v@np.array(K)@v))
 return utility(mu)-(math.sqrt(var) if risk else 0.)
def channel(rs,k,spec):
 X=np.array([xvec(r,0,spec) for r in rs]);Y=np.array([sensor(r,k,spec['sensor']) for r in rs]);U=np.array([utility(r['z']) for r in rs]);w=np.array(weights(rs));A=np.column_stack([X,U])
 coef=np.linalg.solve(2*np.eye(A.shape[1])+A.T@(w[:,None]*A),A.T@(w[:,None]*Y));E=Y-A@coef
 R=(.01*np.eye(Y.shape[1])+E.T@(w[:,None]*E))/(2+w.sum());h=coef[-1];v=np.linalg.solve(R,h)
 return dict(b=coef[:-1].tolist(),h=h.tolist(),R=R.tolist(),v=v.tolist(),J=float(h@v),n=len(rs),weight=float(w.sum()))
def read_score(m,r,k,spec):
 if spec['op'] in ('KG','DIAG','MI','FEP'):
  c=m['channel'][str(k)];J=c['J'];s=r['diagonal'] if spec['op']=='DIAG' else r['variance'];z=float(np.asarray(c['v'])@(np.asarray(sensor(r,k,spec['sensor']))-np.asarray(xvec(r,0,spec))@np.asarray(c['b'])))
  return r['mean']+s*(z-J*r['mean'])/(1+J*s)
 return score(m['read'][str(k)],xvec(r,k,spec),spec['risk']=='LCB')
def choose(m,r,k,spec):return read_score(m,r,k,spec)>0
def terminal(m,r,k,spec):
 z=np.array(r['z']) if choose(m,r,k,spec) else np.zeros(2)
 return z+np.array([0.,r['trace'][str(k)]['extra']])
def continuation(m,r,k,spec):
 if spec['op'] in ('KG','DIAG','MI','FEP'):return k<2
 if spec['op'] in ('FORCE1','FORCE2','FORCE3'):return k<int(spec['op'][-1])
 if spec['op'] in ('ADAPT','FORCEADAPT'):return score(m['gain'].get(str(k)),xvec(r,k,spec))>0
 return False
def finish(m,r,spec,start=1):
 k=start
 while k<3 and continuation(m,r,k,spec):k+=1
 return k,terminal(m,r,k,spec)
def pre_score(m,r,spec):
 op=spec['op']
 if op=='FREE':return -math.inf
 if op in ('KG','DIAG','MI','FEP'):
  c=m['channel']['2'];s=r['diagonal'] if op=='DIAG' else r['variance'];J=c['J'];kg=contrast_kg(r['mean'],s,J);mi=.5*math.log1p(J*s)
  return ((.01*mi) if op=='MI' else kg+.01*mi if op=='FEP' else kg)-2*PRICE
 if op=='ADAPT' or op=='FORCEADAPT':return score(m.get('pre'),xvec(r,0,spec))
 return r['mean'] # fixed forced controls use frozen best rival
def select(m,prs,spec):
 if not prs or spec['op']=='FREE':return None
 b=max(prs,key=lambda r:(round(pre_score(m,r,spec),12),-r['b']))
 if spec['op'].startswith('FORCE') or pre_score(m,b,spec)>0:return b['b']
 return None
def folds(rs):
 ids=sorted(set(r['family'] for r in rs));n=min(3,len(ids))
 if n<2:return []
 return [([r for r in rs if r['family'] not in set(ids[i::n])],[r for r in rs if r['family'] in set(ids[i::n])]) for i in range(n)]
class Trainer:
 def __init__(self):self.cache={}
 def cached(self,kind,rs,spec,fn):
  key=(kind,tuple(sorted(set(r['family'] for r in rs))),tuple(spec['groups']),spec['sensor'],spec['risk'])
  if key not in self.cache:self.cache[key]=fn()
  return self.cache[key]
 def read(self,rs,spec):
  def make():
   return dict(read={str(k):fit_joint(rs,k,spec,[r['z'] for r in rs]) for k in (1,2,3)},channel={str(k):channel(rs,k,spec) for k in (1,2,3)})
  return self.cached('read',rs,spec,make)
 def gain2(self,rs,spec):
  def make():
   xx=[];yy=[]
   for tt,vv in folds(rs):
    m=self.read(tt,spec)
    for r in vv:xx.append(r);yy.append((terminal(m,r,3,spec)-terminal(m,r,2,spec)).tolist())
   return fit_joint(xx,2,spec,yy)
  return self.cached('gain2',rs,spec,make)
 def gain1(self,rs,spec):
  def make():
   xx=[];yy=[]
   for tt,vv in folds(rs):
    m=self.read(tt,spec);g2=self.gain2(tt,spec)
    for r in vv:
     k=3 if score(g2,xvec(r,2,spec))>0 else 2
     xx.append(r);yy.append((terminal(m,r,k,spec)-terminal(m,r,1,spec)).tolist())
   return fit_joint(xx,1,spec,yy)
  return self.cached('gain1',rs,spec,make)
 def adaptive(self,rs,spec):
  return dict(self.read(rs,spec),gain={'1':self.gain1(rs,spec),'2':self.gain2(rs,spec)})
 def build(self,rs,spec):
  if spec['op']=='FREE':return {}
  if spec['op'] not in ('ADAPT','FORCEADAPT'):return self.read(rs,spec)
  m=self.adaptive(rs,spec);xx=[];yy=[]
  for tt,vv in folds(rs):
   mm=self.adaptive(tt,spec)
   for r in vv:
    _,z=finish(mm,r,spec);xx.append(r);yy.append(z.tolist())
  m['pre']=fit_joint(xx,0,spec,yy)
  return m
def diagnostic(m,rs,spec,k):
 if not rs:return {}
 w=np.array(weights(rs));u=np.array([utility(r['z']) for r in rs]);pre=np.array([r['mean'] for r in rs]);post=np.array([read_score(m,r,k,spec) for r in rs])
 return dict(n=len(rs),pre_rmse=float(np.sqrt(np.average((pre-u)**2,weights=w))),post_rmse=float(np.sqrt(np.average((post-u)**2,weights=w))))
