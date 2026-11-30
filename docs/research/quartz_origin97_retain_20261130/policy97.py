"""Retained baseline with one paid visit. Future labels are training-only."""
import options95 as op
import collections as C,numpy as np
PRICE=.01
def baseline(r):return r['readouts']['0']
def pool(r,k):
 b=baseline(r);s=r['stages'][str(k)]
 return sorted(({b,r['prior']}|({r['readouts']['1']} if k else set()))&set(s['safe']))
def x(r,k,a,b,spec):return op.features(r['stages'][str(k)],a,b,r['seed'],spec['features'])
def val(r,a):return np.array(r['labels'][str(a)],float)
def fit_reads(rows,spec):
 out={}
 for k in (0,1):
  n=C.Counter(r['family'] for r in rows);data=[]
  for r in rows:
   b=baseline(r);aa=[a for a in pool(r,k) if a!=b]
   for a in aa:data.append((x(r,k,a,b,spec),(val(r,a)-val(r,b)).tolist(),1/(n[r['family']]*len(aa))))
  out[str(k)]=op.fit(data)
 return out
def select(read,r,k,spec):
 b=baseline(r)
 assert b in pool(r,k)
 def score(a):return 0. if a==b else op.predict(read[str(k)],x(r,k,a,b,spec),gate=spec['gate'])
 return max(pool(r,k),key=lambda a:(round(score(a),12),a==b,-a))
def fit(rows,spec,time_tax):
 data=[];n=C.Counter(r['family'] for r in rows)
 for fold in op.folds(rows):
  train=[r for r in rows if r['family'] not in fold];test=[r for r in rows if r['family'] in fold]
  model=fit_reads(train,spec)
  for r in test:
   a0=select(model,r,0,spec);a1=select(model,r,1,spec);b=baseline(r)
   d=val(r,a1)-val(r,a0);dc=r['stages']['1']['physical']-r['stages']['0']['physical'];assert dc>=0
   if a0==a1:assert np.all(d==0)
   data.append((x(r,0,a0,b,spec),[float(d[0]),float(d[1]+dc)],1/n[r['family']]))
 assert len(data)==len(rows)
 return dict(spec=spec,read=fit_reads(rows,spec),gain=op.fit(data),time_tax=time_tax,n=len(rows),families=len(n))
def start(m,r):
 b=baseline(r);a=select(m['read'],r,0,m['spec'])
 g=op.predict(m['gain'],x(r,0,a,b,m['spec']),gate=m['spec']['gate'])-m['time_tax']
 return int(g>0),a
def offline(m,r):
 k,a=start(m,r)
 if k:a=select(m['read'],r,1,m['spec'])
 b=baseline(r);delta=val(r,a)-val(r,b);dc=r['stages'][str(k)]['physical']-r['stages']['0']['physical']
 return dict(k=k,a=a,delta_y=float(delta[0]),delta_calls=float(delta[1]+dc),u=float(delta[0]-PRICE*(delta[1]+dc)),u_time=float(delta[0]-PRICE*(delta[1]+dc)-m['time_tax']*k),changed=a!=b)
def reply(s,seed,ctx,model,mem,base_fn):
 k=s['k'];go,b=base_fn(s,seed,ctx);b=int(b)
 assert b in s['safe']
 if k==0 and go:return dict(cmd='options96_choice',base=b,move=b,go=True,target=5)
 if k>0 and mem['target']==5:return dict(cmd='options96_choice',base=b,move=b,go=bool(go),target=5 if go else k)
 if k==0:
  r=dict(seed=seed,stages={'0':s},readouts={'0':b},prior=int(op.prior(s)))
  k1,a=start(model,r)
  return dict(cmd='options96_choice',base=b,move=int(a),go=bool(k1),target=k1)
 assert k==1 and mem['target']==1
 r=dict(seed=seed,stages={'1':s},readouts={'0':mem['bases'][0],'1':b},prior=mem['prior'])
 a=select(model['read'],r,1,model['spec'])
 return dict(cmd='options96_choice',base=b,move=int(a),go=False,target=1)
class Controller:
 def __init__(self,model,seed,ctx,base_fn):
  self.model=model;self.seed=seed;self.ctx=ctx;self.base_fn=base_fn;self.mem=dict(bases=[],prior=None,target=None);self.trace=[]
 def __call__(self,s):
  z=reply(s,self.seed,self.ctx,self.model,self.mem,self.base_fn)
  if s['k']==0:self.mem['prior']=int(op.prior(s))
  self.mem['bases'].append(z['base']);self.mem['target']=z['target']
  self.trace.append(dict(k=s['k'],base=z['base'],move=z['move'],go=z['go'],target=z['target'],physical=s['physical']))
  return z['go'],z['move']
