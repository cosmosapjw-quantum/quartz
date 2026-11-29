"""Actual same-tree paired search evidence, not independent marginal target traces."""
from paths86 import P84,read
from kg84 import projected,argmax,qvalue,obsfeature,PRICE,kg
from action83 import pool
import numpy as np,math,collections as C
from functools import lru_cache
@lru_cache(None)
def frozen_free():
 m=read(P84/'MODEL84.json');return m['grammars'][m['selected']]
def free(pre,base,seed):
 g=frozen_free();ids=pool(pre,base['anchor'],g['spec']['pool']);mu,K=projected(g['model'],pre,base,seed,ids)
 assert set(ids)==set(pool(pre,base['anchor']))
 return argmax(ids,mu,base['anchor']),ids,mu,K
def pair_features(pre,base,seed,f,b):
 from action83 import feature
 ids=pool(pre,base['anchor']);a0=base['anchor']
 def feat(a):
  return feature(pre,base,a,seed,0) if a!=a0 else {k:[0.]*len(v) for k,v in feature(pre,base,next(i for i in ids if i!=a0),seed,0).items()}
 x=feat(f);y=feat(b)
 # difference and baseline pre information, all observable, same fixed support
 return {'CORE':[1.,len(pre['history'])/49,len(ids)/49,*[u-v for u,v in zip(y['CORE'],x['CORE'])]],'INFO':[base['features'][k] for k in ('JSD','SUSC','GAP','PREC')]+[u-v for u,v in zip(y['INFO'],x['INFO'])],'GEOMETRY':[u-v for u,v in zip(y['GEOMETRY'],x['GEOMETRY'])],'SEED':y['SEED']}
def observe(pre,pair,mid):
 f,b=pair;steps=mid['steps'];paths=mid['paths'];k=mid['k'];assert len(steps)==len(paths)==4+k and mid['pair']==list(pair)
 assert [x[0] for x in paths[4:]]==[f,b,b][:k]
 assert mid['physical']==steps[-1][4] and mid['logical']==steps[-1][3]
 vals=[]
 for a,s in zip(pair,mid['states']):
  v=[(t,p) for t,p in zip(steps,paths) if p[0]==a];n=len(v);w=sum(t[1] for t,p in v);replies=C.defaultdict(lambda:[0,0.])
  for t,p in v:
   assert t[0]==p[0]
   if len(p)>1:replies[p[1]][0]+=1;replies[p[1]][1]-=t[1]
  assert s['n']==n and abs(s['w']-w)<1e-12 and s['physical']==mid['physical']
  assert len(s['replies'])==len(replies)
  for u,(m,r) in zip(sorted(s['replies']),sorted(replies.items())):assert u[:2]==[m,r[0]] and abs(u[2]-r[1])<1e-12
  lo,hi=next((l,u) for m,l,u in pre['bounds'] if m==a)
  q=max(lo,min(hi,w/n if n else 0.));rn=sum(r[0] for r in replies.values())
  prob=[r[0]/rn for r in replies.values()] if rn else []
  entropy=-sum(t*math.log(t) for t in prob)/math.log(49) if prob else 0.
  worst=min((-r[1]/r[0] for r in replies.values()),default=q)
  vv=[t[1] for t,p in zip(steps[4:],paths[4:]) if p[0]==a];mean=sum(vv)/len(vv) if vv else 0.
  vals.append([q-qvalue(pre,a),q,worst,entropy,max(prob,default=0.),mean,float(bool(vv)),n/7.,sum(len(p) for t,p in v)/max(1,n)/7.])
 # observed contrast, individual measurements (including availability mask), path length.
 x,y=vals
 return dict(y=[u-v for u,v in zip(y,x)]+x+y,extra=mid['physical']-pre['physical'],k=k)
def trace(pre,r,pair):
 z=r['resident76'];assert z['pair86']==list(pair)
 out={str(t['k']):observe(pre,pair,t) for t in z['pair_trace86']}
 assert list(out)==[str(i) for i in range(1,len(out)+1)] and out[str(len(out))]['extra']==r['actual_nn']-pre['physical']
 return out
def contrast_kg(m,s,J):
 if J<=0 or s<=0:return 0.
 d=s*math.sqrt(J/(1+J*s));x=abs(m)/d
 return max(0.,d*math.exp(-x*x/2)/math.sqrt(2*math.pi)-abs(m)*.5*math.erfc(x/math.sqrt(2)))
def contrast_update(mu,K,l,h,R,y):
 v=np.linalg.solve(R,h);J=float(h@v);z=float(v@y);m=float(l@mu);s=float(l@K@l)
 return mu+(K@l)*(z-J*m)/(1+J*s),K-np.outer(K@l,K@l)*J/(1+J*s)
