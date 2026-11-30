"""Retained GEOM plus one out-of-shortlist geometry challenger, no added NN calls."""
import options95 as op
from candidates98 import challenger
import numpy as np,collections as C
def feature(r,spec):
 return op.features(r['snapshot'],r['challenger'],r['base'],r['seed'],spec['features'])
def label(r):
 return (np.array(r['labels'][str(r['challenger'])],float)-np.array(r['labels'][str(r['base'])],float)).tolist()
def train(rows,spec):
 n=C.Counter(r['family'] for r in rows if r['challenger'] is not None)
 z=[(feature(r,spec),label(r),1/n[r['family']]) for r in rows if r['challenger'] is not None]
 return dict(spec=spec,read=op.fit(z),n=len(z),families=len(n))
def choice(m,s,b,seed):
 a=challenger(s,b)
 if a is None:return b
 x=op.features(s,a,b,seed,m['spec']['features'])
 return a if round(op.predict(m['read'],x,gate=m['spec']['gate']),12)>0. else b
def offline(m,r):
 a=choice(m,r['snapshot'],r['base'],r['seed'])
 y,c=(np.array(r['labels'][str(a)])-np.array(r['labels'][str(r['base'])])).tolist()
 return dict(move=int(a),changed=a!=r['base'],dy=y,dc=c,u=y-.01*c)
def reply(s,seed,ctx,m,mem,base_fn):
 k=s['k'];go,b=base_fn(s,seed,ctx);b=int(b)
 if k==0 and not go:
  a=choice(m,s,b,seed);return dict(cmd='options96_choice',base=b,move=int(a),go=False,target=0)
 assert k==0 or mem['target']==5
 return dict(cmd='options96_choice',base=b,move=b,go=bool(go),target=5 if go else k)
class Controller:
 def __init__(self,m,seed,ctx,base_fn):
  self.m=m;self.seed=seed;self.ctx=ctx;self.base_fn=base_fn;self.mem=dict(target=None);self.trace=[]
 def __call__(self,s):
  z=reply(s,self.seed,self.ctx,self.m,self.mem,self.base_fn)
  self.mem['target']=z['target']
  self.trace.append(dict(k=s['k'],base=z['base'],move=z['move'],go=z['go'],target=z['target'],physical=s['physical']))
  return z['go'],z['move']
