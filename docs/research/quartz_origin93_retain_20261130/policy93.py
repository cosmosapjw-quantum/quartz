"""Readout-only intervention after frozen SX2 stopping decision."""
from paths93 import *
from early87 import context
from policy92 import vector
from math import asin,sqrt,pi
from policy83 import predict
from policy91 import distribution,empty,add
PRICE=.01
def features(s,seed,a,b):
 es={m:(n,w,p) for m,n,w,p in s['edges'] if m in s['safe']}
 gg=dict(s['geometry']);bd={m:(l,u) for m,l,u in s['bounds']};ps=max(1e-15,sum(v[2] for v in es.values()));n0=max(1,sum(v[0] for v in es.values()))
 def local(m):
  n,w,p=es[m];l,u=bd[m];p=p/ps
  return [n/n0,max(l,min(u,w/n if n else 0)),p,l,u,sum(gg[m][:6])/6.,2*asin(sqrt(max(0.,min(1.,p))))/pi]
 x,y=local(a),local(b);ct=context(s,seed);delta=[v-u for u,v in zip(x,y)]
 return [1.,s['k']/2.,len(s['history'])/49.,*delta[:6],x[1],x[2],y[1],y[2],delta[6],ct[6],ct[8],delta[6]*ct[8],delta[5]*ct[6],float(seed==41),float(seed==211)]
def ids(sp):
 return list(range(13))+([18,19] if sp['features']=='CORE' else [13,14,15,18,19] if sp['features']=='FISH' else list(range(13,20)))
def cell(x,sp):
 geo=(int(x[5]>0),int(x[8]>0),int(x[3]>0),int(x[1]==1))
 info=(int(x[13]>0),int(x[14]>.6),int(x[15]>.1))
 return str(geo if sp['features']=='CORE' else info if sp['features']=='FISH' else (geo,info))
def gain(g,x,k):
 z=g['model'].get(str(k))
 if z is None:return 0.
 sp=g['spec']
 if sp['kind']=='GAUSS':
  u,v=predict(z,[x[i] for i in ids(sp)])
  return float(u[0]-PRICE*u[1])
 q=distribution(z['global'],z['cells'].get(cell(x,sp),empty()))
 return float(q['net']-(sqrt(q['var']) if sp['kind']=='RISK' else 0.))
def readout(name,g,s,seed,z,go,a):
 k=z['k'];prev=z['prev'];cur=z['base'];eligible=not go and z['after'] and k in (1,2) and prev!=cur and prev is not None
 if not eligible:return int(a),None
 assert prev in s['safe'] and cur in s['safe']
 x=features(s,seed,cur,prev)
 v=0. if name=='NORETAIN' else 1. if name=='ALWAYS' else gain(g,x,k)
 a1=prev if v>0 else cur
 return int(a1),dict(eligible=True,previous=prev,current=cur,chosen=a1,gain=float(v))
