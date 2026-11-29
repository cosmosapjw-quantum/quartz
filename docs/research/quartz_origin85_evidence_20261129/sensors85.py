"""Actual chronological path/return evidence. No extra evaluation for observation extraction."""
from paths85 import D
import collections as C,math,numpy as np
FID=(1,2,4)
NAMES=('dq','reply_min_delta','reply_entropy_delta','reply_concentration_delta','return_mean','return_spread','depth_mean','terminal_fraction')
def state(pre,result,a,k,check=True):
 p=result['resident76'];steps=result['allocation65']['steps'];paths=p['paths'];assert len(steps)==len(paths)>=4+k
 assert p['prefix']==pre and p['target84']==a and all(path[0]==a for path in paths[4:4+k])
 chosen=[(s,path) for s,path in zip(steps[:4+k],paths[:4+k]) if path[0]==a]
 assert all(s[0]==path[0] and len(path)>=1 for s,path in chosen)
 n=len(chosen);w=sum(s[1] for s,path in chosen);reply=C.defaultdict(lambda:[0,0.])
 for s,path in chosen:
  if len(path)>1:reply[path[1]][0]+=1;reply[path[1]][1]-=s[1]
 r=dict(k=k,n=n,w=w,physical=steps[3+k][4],logical=steps[3+k][3],expanded=any(len(path)>1 or not s[2] for s,path in chosen),replies=[[m,*v] for m,v in sorted(reply.items())])
 if k==0:
  e=next(z for z in pre['edges'] if z[0]==a);assert n==e[1] and abs(w-e[2])<1e-12 and r['physical']==pre['physical']
 if check and 'trace85' in p:
  t=next(t for t in p['trace85'] if t['k']==k)
  assert all(t[j]==r[j] for j in ('k','n','physical','logical','expanded')) and abs(t['w']-r['w'])<1e-12
  assert len(t['replies'])==len(r['replies'])
  for u,v in zip(sorted(t['replies']),r['replies']):assert u[:2]==v[:2] and abs(u[2]-v[2])<1e-12
 return r
def observables(pre,result,a,k,check=True):
 before=state(pre,result,a,0,check);after=state(pre,result,a,k,check)
 lo,hi=next((l,u) for m,l,u in pre['bounds'] if m==a)
 def f(z):
  q=max(lo,min(hi,z['w']/z['n'] if z['n'] else 0.))
  rn=sum(e[1] for e in z['replies'])
  # Child node is opponent-to-move: root perspective is the negative of its edge mean.
  minimum=min((-w/n for _,n,w in z['replies']),default=q)
  p=[n/rn for _,n,w in z['replies']] if rn else []
  entropy=-sum(x*math.log(x) for x in p)/math.log(49) if rn else 0.
  return np.array([q,minimum,entropy,max(p,default=0.)])
 v=(f(after)-f(before)).tolist();steps=result['allocation65']['steps'][4:4+k];paths=result['resident76']['paths'][4:4+k]
 vals=[s[1] for s in steps];mu=sum(vals)/k;std=math.sqrt(sum((x-mu)**2 for x in vals)/k)
 y=v+[mu,std,sum(len(x) for x in paths)/k/7,sum(s[2] for s in steps)/k]
 assert len(y)==len(NAMES) and np.isfinite(y).all()
 return dict(y=y,extra=after['physical']-before['physical'])
def trace(pre,r,a,check=True):
 return {str(k):observables(pre,r,a,k,check) for k in FID if k<=len(r['resident76']['paths'])-4}
def vector(tr,k,kind):
 if kind=='Q':return [tr[str(k)]['y'][0]]
 if kind=='CORE':return [tr[str(k)]['y'][i] for i in (0,1,4,5,6,7)]
 if kind=='VEC':return tr[str(k)]['y']
 if kind=='TRACE':return [x for j in FID if j<=k for x in tr[str(j)]['y']]
 raise ValueError(kind)
