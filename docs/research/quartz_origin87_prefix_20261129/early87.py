"""Only observed prefix features. Historical stage4 fit supplies coefficient prior, not fake early observations."""
from paths87 import D,P84,P85,read
from action83 import pool
from kg84 import projected,argmax
from pair86 import free
from policy83 import fit,predict
import math,numpy as np,collections as C
from functools import lru_cache
STAGES=(0,1,2,4);PRICE=.01
GROUPS=('CORE','INFO','GEOMETRY','SEED')
def clean(s):
 return {k:v for k,v in s.items() if k not in ('k','steps','paths')}|{'type':'origin76_prefix'}
def context(s,seed):
 es=[e for e in s['edges'] if e[0] in s['safe']];P=np.array([e[3] for e in es]);P=P/max(P.sum(),1e-15);V=np.array([e[1] for e in es],float);N=sum(V);V=V/max(1,N)
 p=sorted(P,reverse=True);q=sorted(V,reverse=True)
 ent=lambda z:float(-sum(x*math.log(x) for x in z if x>0)/math.log(49))
 H=ent(P);Hv=ent(V);M=(P+V)/2 if N else P
 J=ent(M)-.5*(H+Hv) if N else 0.
 return [1.,len(s['history'])/49,len(es)/49,N/4.,p[0],p[0]-(p[1] if len(p)>1 else 0.),H,Hv,J,q[0],q[0]-(q[1] if len(q)>1 else 0.),float(seed==41),float(seed==211)]
def margin(s):return context(s,101)[5]
def support(s,kind='UNION'):
 return pool(s,s['incumbent'],kind)
def features(s,a,seed,groups):
 base=s['incumbent'];es={m:(n,w,p) for m,n,w,p in s['edges'] if m in s['safe']};bounds={m:(l,u) for m,l,u in s['bounds']};g=dict(s['geometry']);n0=max(1,sum(v[0] for v in es.values()));p0=max(1e-15,sum(v[2] for v in es.values()))
 def x(m):
  n,w,p=es[m];l,u=bounds[m];q=max(l,min(u,w/n if n else 0.));z=g[m][:6]
  return [n/n0,float(n>0),q,p/p0,l,u,math.log(max(1e-8,p/p0))/12,math.sqrt(max(0,p/p0)),*[v/(1+abs(v)) for v in z]]
 z=x(a);b=x(base);v=[a-b for a,b in zip(z,b)];ct=context(s,seed)
 f={'CORE':[1.,ct[1],ct[2],ct[3],*v[:8],z[1],z[2],z[3],b[1],b[2],b[3]],'INFO':[ct[4],ct[5],ct[6],ct[7],ct[8],ct[9],ct[10],v[2]*ct[8]],'GEOMETRY':v[8:]+z[8:],'SEED':[ct[-2],ct[-1],v[2]*ct[-2],v[2]*ct[-1]]}
 return [t for k in GROUPS if k in groups for t in f[k]]
def label(r,a,mode='C0'):
 if a==r['anchor']:return np.zeros(2)
 return np.asarray(r['labels'][str(a)]['z' if mode=='C0' else 'sensitivity'],float)
def utility(z):return float(z[0]-PRICE*z[1])
def fit_prior(hist,groups):
 rows=[];ct=C.Counter(r['family'] for r in hist)
 for r in hist:
  pre=dict(r['pre'],incumbent=r['anchor'])
  for a in r['labels']:
   rows.append((features(pre,int(a),r['seed'],groups),r['labels'][a]['z'],1/(ct[r['family']]*len(r['labels']))))
 return fit(rows,list(groups))
def fit_stage(rs,k,spec,prior=None):
 ct=C.Counter(r['family'] for r in rs);rows=[]
 for r in rs:
  s=r['stages'][str(k)];a0=s['incumbent'];ids=support(s,spec['pool']);w=1/(ct[r['family']]*max(1,len(ids)-1))
  for a in ids:
   if a!=a0:rows.append((features(s,a,r['seed'],spec['groups']),(label(r,a)-label(r,a0)).tolist(),w))
 if not rows:return None
 if prior is None:return fit(rows,spec['groups'])
 X=np.asarray([x for x,z,w in rows]);Y=np.asarray([z for x,z,w in rows])/[1.,16.];w=np.asarray([w for x,z,w in rows]);B0=np.asarray(prior['M']);L=2*np.eye(X.shape[1])+X.T@(w[:,None]*X);P=np.linalg.solve(L,np.eye(len(L)))
 M=np.linalg.solve(L,2*B0+X.T@(w[:,None]*Y));E=Y-X@M;delta=M-B0;S=(np.eye(2)+E.T@(w[:,None]*E)+2*delta.T@delta)/(2+w.sum())
 assert np.linalg.eigvalsh(S).min()>0
 return dict(groups=spec['groups'],M=M.tolist(),P=P.tolist(),Sigma=S.tolist(),weight=float(w.sum()),n=len(X),scale=[1,16],prior='historical-stage4-coefficients')
@lru_cache(None)
def old84():return read(P84/'MODEL84.json')
@lru_cache(None)
def old85():return read(P85/'MODEL85.json')
def frozen_move(s,seed,doc,ref,b,which):
 base=b.choose(clean(s),doc,ref,b.config([],4,False),.5)
 if which=='KX5':
  f,_,_,_=free(clean(s),base,seed);return f
 m=old85();g=m['grammars'][m['selected']];ids=pool(s,base['anchor'],g['spec']['pool']);mu,K=projected(g['model'],s,base,seed,ids)
 return argmax(ids,mu,base['anchor'])
def action(m,s,seed,spec,doc,ref,b):
 a0=s['incumbent'];ids=support(s,spec['pool']);k=int(s['k'])
 if k==4 and spec['terminal']=='KX5':return frozen_move(s,seed,doc,ref,b,'KX5')
 if spec['read']=='ANCHOR':return a0
 if spec['read']=='PRIOR':return min(ids,key=lambda a:(-next(e[3] for e in s['edges'] if e[0]==a),a))
 mod=m['read'][str(k)]
 def sc(a):
  if a==a0 or mod is None:return 0.
  mu,cov=predict(mod,features(s,a,seed,spec['groups']));v=np.array([1.,-PRICE]);var=max(0.,float(v@np.asarray(cov)@v));u=utility(mu)
  return u-(math.sqrt(var) if spec['read']=='LCB' else 0.)
 return min(ids,key=lambda a:(-round(sc(a),12),a!=a0,a))
def gate_x(s,seed,a):
 ct=context(s,seed);e=next(e for e in s['edges'] if e[0]==a);return [*ct,*features(s,a,seed,['CORE','GEOMETRY'])]
def gain(m,s,seed,a):
 mod=m.get('gain',{}).get(str(s['k']))
 return utility(predict(mod,gate_x(s,seed,a))[0]) if mod else 0.
def should_go(m,s,seed,a,spec):
 k=s['k']
 if k==4:return False
 if spec['stop']=='ADAPT':return gain(m,s,seed,a)>0
 if spec['stop']=='ENTROPY':
  # exploratory MI-inspired state uncertainty threshold, fixed before fitting
  return context(s,seed)[6]>.6 and context(s,seed)[5]<.08
 return k<int(spec['stop'])
def choose(m,r,spec,doc,ref,b,start=0):
 for k in STAGES[STAGES.index(start):]:
  s=r['stages'][str(k)];a=action(m,s,r['seed'],spec,doc,ref,b)
  if not should_go(m,s,r['seed'],a,spec):return k,a
 raise AssertionError('no stop')
def full(m,r,spec,doc,ref,b,start=0):
 k,a=choose(m,r,spec,doc,ref,b,start);return label(r,a)+np.array([0.,r['stages'][str(k)]['physical']])
class Trainer:
 def __init__(self,hist,doc,ref,b):self.hist=hist;self.doc=doc;self.ref=ref;self.b=b;self.cache={};self.priors={}
 def read(self,rs,spec):
  key=('read',tuple(sorted(set(r['family'] for r in rs))),tuple(spec['groups']),spec['pool'],spec['transfer'],spec['read'] in ('MEAN','LCB'))
  if key not in self.cache:
   prior=None
   if spec['transfer']:
    g=tuple(spec['groups'])
    if g not in self.priors:self.priors[g]=fit_prior(self.hist,g)
    prior=self.priors[g]
   self.cache[key]={str(k):fit_stage(rs,k,spec,prior) for k in STAGES} if spec['read'] in ('MEAN','LCB') else {}
  return self.cache[key]
 def build(self,rs,spec,depth=0):
  key=('all',tuple(sorted(set(r['family'] for r in rs))),str(spec),depth)
  if key in self.cache:return self.cache[key]
  m=dict(read=self.read(rs,spec),gain={})
  if spec['stop']=='ADAPT':
   # Nested OOF backward gain: learn continuation from downstream policies trained without held-out families.
   for k in (2,1,0):
    if k<depth:continue
    data=[];fam=sorted(set(r['family'] for r in rs));n=min(3,len(fam));ct=C.Counter(r['family'] for r in rs)
    if n<2:continue
    for i in range(n):
     test=set(fam[i::n]);tt=[r for r in rs if r['family'] not in test];vv=[r for r in rs if r['family'] in test];mm=self.build(tt,spec,{2:4,1:2,0:1}[k])
     for r in vv:
      s=r['stages'][str(k)];a=action(mm,s,r['seed'],spec,self.doc,self.ref,self.b)
      z=full(mm,r,spec,self.doc,self.ref,self.b,STAGES[STAGES.index(k)+1])-(label(r,a)+np.array([0.,s['physical']]))
      data.append((gate_x(s,r['seed'],a),z.tolist(),1/ct[r['family']]))
    if data:m['gain'][str(k)]=fit(data,['GATE'])
  self.cache[key]=m;return m
