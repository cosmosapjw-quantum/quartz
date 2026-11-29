"""Actual early deferral to frozen KX5; categorical signed payoff/future cost.
Historical family-weighted power likelihood; no iid visit interpretation.
"""
from paths88 import P87,read
from early87 import STAGES,PRICE,context,features,label,utility,frozen_move,support,action as oldaction,should_go as oldgo,gate_x
from policy83 import fit,predict
from functools import lru_cache
import numpy as np,collections as C,math
DVAL=(-2,-1,0,1,2)
@lru_cache(None)
def oldmodel():return read(P87/'MODEL87.json')
def expanded(s,kind):
 if kind=='FROZEN':return support(s)
 es={m:(n,w,p) for m,n,w,p in s['edges'] if m in s['safe']};g=dict(s['geometry'])
 prior=sorted(es,key=lambda a:(-es[a][2],a))[:5]
 geo=sorted(es,key=lambda a:(-sum(g[a][:6]),-es[a][2],a))[:4]
 direction=[min(es,key=lambda a:(-sum(g[a][j:j+3]),-es[a][2],a)) for j in (0,3)]
 fixed=set(prior+geo+direction)
 return sorted(fixed if kind=='FIXED' else fixed|set(support(s)))
def readscore(s,a,seed):
 g=oldmodel()['grammars']['E13'];m=g['model']['read'][str(s['k'])];sp=g['spec']
 return 0. if a==s['incumbent'] or m is None else utility(predict(m,features(s,a,seed,sp['groups']))[0])
def early(s,seed,sp,doc,ref,b):
 if s['k']==4:return frozen_move(s,seed,doc,ref,b,'KX5')
 if sp['support']=='FROZEN':
  g=oldmodel()['grammars']['E13'];return oldaction(g['model'],s,seed,g['spec'],doc,ref,b)
 ids=expanded(s,sp['support'])
 return min(ids,key=lambda a:(-round(readscore(s,a,seed),12),a!=s['incumbent'],a))
def descriptors(s,seed,a):
 ct=context(s,seed);es={m:(n,w,p) for m,n,w,p in s['edges'] if m in s['safe']};gg=dict(s['geometry']);bd={m:(l,u) for m,l,u in s['bounds']}
 pr=sorted(es,key=lambda m:(-es[m][2],m));ge=sorted(es,key=lambda m:(-sum(gg[m][:6]),-es[m][2],m))
 # Numerical features available at current stage only. Fixed compact context.
 return [ct[5],float(pr.index(a)<2),float(ge.index(a)<2),float(len(s['history'])>=8),float(bd[a][0]==bd[a][1]),ct[6],ct[8],float(es[a][0]>0)]
def cell(x,kind,cuts):
 margin,pr,ge,late,exact,H,J,visited=x
 geo=(int(ge),int(late),int(exact))
 info=(int(margin<=cuts[0]),int(pr),int(H>=cuts[1]),int(J>=cuts[2]))
 if kind=='GEO':return str(geo)
 if kind=='INFO':return str(info)
 if kind=='JOINT':return str((geo,info))
 return 'GLOBAL'
def conditional(p,vals,f,s,kind):
 # DOWN deliberately ignores negative payoff rescue outcomes, but not cost.
 return sum(w*((max(d,0) if kind=='DOWN' else d)-PRICE*(c+t)) for w,d,c,t in zip(p,vals,f,s))
def fit_cat(rows,kind):
 assert rows
 if kind=='ADD':return dict(kind='ADD',parts=[fit_cat(rows,k) for k in ('GEO','INFO')])
 X=np.asarray([x for x,z,w in rows]);cuts=[float(np.median(X[:,i])) for i in (0,5,6)]
 def empty():return dict(n=[0.]*5,f=[0.]*5,s=[0.]*5)
 glob=empty();loc={}
 for x,z,w in rows:
  d,f,s=map(float,z);i=DVAL.index(int(d));assert d==DVAL[i] and s>=0
  k=cell(x,kind,cuts);a=loc.setdefault(k,empty())
  for v in (glob,a):v['n'][i]+=w;v['f'][i]+=w*f;v['s'][i]+=w*s
 return dict(kind=kind,cuts=cuts,global_=glob,local=loc,n=len(rows),weight=sum(glob['n']))
def predict_cat(m,x):
 if m['kind']=='ADD':
  a,b=[predict_cat(v,x) for v in m['parts']]
  p=[(u+v)/2 for u,v in zip(a['p'],b['p'])]
  # Combine conditional costs by mixture mass, not by unweighted conditional average.
  f=[(u*fa+v*fb)/(u+v) for u,v,fa,fb in zip(a['p'],b['p'],a['f'],b['f'])]
  s=[(u*fa+v*fb)/(u+v) for u,v,fa,fb in zip(a['p'],b['p'],a['s'],b['s'])]
  return dict(p=p,f=f,s=s)
 g=m['global_'];l=m['local'].get(cell(x,m['kind'],m['cuts']),dict(n=[0.]*5,f=[0.]*5,s=[0.]*5))
 # Leave-cell-out empirical prior. If no outside data, symmetric .1 per class.
 outside=[max(0.,a-b) for a,b in zip(g['n'],l['n'])];n=sum(outside)
 prior=[(v+.1)/(n+.5) for v in outside]
 p=[(v+2*q)/(sum(l['n'])+2) for v,q in zip(l['n'],prior)]
 f=[(v+2*(a-v)/(u+1))/(w+2) for a,v,u,w in zip(g['f'],l['f'],outside,l['n'])]
 # S is nonnegative and known in fixed deterministic max horizon only at collection.
 # Estimate from pooled measured S, including conditional class information.
 sm=sum(g['s'])/max(1e-12,sum(g['n']))
 s=[(v+2*((a-v+sm)/(u+1)))/(w+2) for a,v,u,w in zip(g['s'],l['s'],outside,l['n'])]
 assert abs(sum(p)-1)<1e-10 and min(p)>0 and min(s)>=-1e-10
 return dict(p=p,f=f,s=s)
def decision(m,s,seed,sp,doc,ref,b):
 a=int(early(s,seed,sp,doc,ref,b));k=s['k']
 if k==4 or sp['gate']=='NONE':return False,a,None
 mod=m['gates'].get(str(k))
 if mod is None:return False,a,None
 if sp['gate']=='GAUSS':
  d,c=predict(mod,gate_x(s,seed,a))[0];g=float(d-PRICE*c);o=dict(gain=g,payoff=d,cost=c)
 else:
  o=predict_cat(mod,descriptors(s,seed,a));g=conditional(o['p'],DVAL,o['f'],o['s'],sp['gate'])
  if sp['gate']=='FEP':g+=PRICE*context(s,seed)[6]
  o=dict(o,gain=g)
 return bool(g>0),a,o
def choose(m,r,sp,doc,ref,b,start=0):
 for k in STAGES[STAGES.index(start):]:
  s=r['stages'][str(k)];go,a,_=decision(m,s,r['seed'],sp,doc,ref,b)
  if not go:return k,a
 raise AssertionError('no stop')
def label_gain(r,k,a,k1,a1):
 z=label(r,a1)-label(r,a);S=r['stages'][str(k1)]['physical']-r['stages'][str(k)]['physical'];assert S>=0
 return [float(z[0]),float(z[1]),float(S)]
class Trainer:
 def __init__(self,hist,doc,ref,b):self.hist=hist;self.doc=doc;self.ref=ref;self.b=b;self.cache={}
 def build(self,rs,sp,start=0):
  if sp['gate']=='NONE':return dict(gates={})
  # Old real stage data only for the frozen support; expanded candidates are not imputed.
  rr=(self.hist+rs) if sp['support']=='FROZEN' else rs
  return self._fit(rr,sp,start)
 def _fit(self,rs,sp,start):
  key=(tuple(sorted(set(r['family'] for r in rs))),str(sp),start)
  if key in self.cache:return self.cache[key]
  m=dict(gates={});fam=sorted(set(r['family'] for r in rs));ct=C.Counter(r['family'] for r in rs)
  for k in (2,1,0):
   if k<start or not rs:continue
   dat=[]
   def add(r,mm):
    s=r['stages'][str(k)];a=early(s,r['seed'],sp,self.doc,self.ref,self.b)
    k1,a1=choose(mm,r,sp,self.doc,self.ref,self.b,STAGES[STAGES.index(k)+1]) if mm is not None else (4,frozen_move(r['stages']['4'],r['seed'],self.doc,self.ref,self.b,'KX5'))
    z=label_gain(r,k,a,k1,a1);w=1/ct[r['family']]
    if sp['gate']=='GAUSS':dat.append((gate_x(s,r['seed'],a),[z[0],z[1]+z[2]],w))
    else:dat.append((descriptors(s,r['seed'],a),z,w))
   if sp['target']=='SEQ' and k!=2 and len(fam)>=2:
    n=min(3,len(fam))
    for i in range(n):
     test=set(fam[i::n]);tt=[r for r in rs if r['family'] not in test];vv=[r for r in rs if r['family'] in test]
     mm=self._fit(tt,sp,STAGES[STAGES.index(k)+1])
     for r in vv:add(r,mm)
   else:
    for r in rs:add(r,None)
   m['gates'][str(k)]=fit(dat,['RESCUE']) if sp['gate']=='GAUSS' else fit_cat(dat,sp['cell'])
  self.cache[key]=m;return m
