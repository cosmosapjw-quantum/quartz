"""Selective one-step/full rescue of the *frozen GEOM stop*, not a replacement stop model.
Historical stage observations are development. Fresh TRAIN/CAL selection, no TEST use."""
from paths89 import P87,read
from early87 import action,should_go,choose as choose87,STAGES,label,context,gate_x,utility,PRICE
from rescue88 import descriptors,fit_cat,predict_cat,DVAL,conditional
from policy83 import fit,predict
from functools import lru_cache
from collections import Counter
import numpy as np
@lru_cache(None)
def geom():
 g=read(P87/'MODEL87.json')['grammars']['E13'];return g['model'],g['spec']
def base(s,seed,doc,ref,b):
 m,sp=geom();a=int(action(m,s,seed,sp,doc,ref,b));return bool(should_go(m,s,seed,a,sp)),a
def raw(r,doc,ref,b):
 m,sp=geom();k,a=choose87(m,r,sp,doc,ref,b)
 if k==4:return None
 s=r['stages'][str(k)]
 k1,a1=choose87(m,r,sp,doc,ref,b,STAGES[STAGES.index(k)+1])
 a4=action(m,r['stages']['4'],r['seed'],sp,doc,ref,b)
 z={}
 for mode,j,aa in [('NEXT',k1,a1),('FULL',4,a4)]:
  d=label(r,aa)-label(r,a);c=r['stages'][str(j)]['physical']-s['physical']
  assert c>=0 and d[0] in DVAL
  z[mode]=dict(k=j,a=aa,delta=[float(d[0]),float(d[1]),float(c)])
 return dict(family=r['family'],k=k,a=a,desc=descriptors(s,r['seed'],a),x=gate_x(s,r['seed'],a),z=z)
_RAW={}
def fit_gate(rs,spec,doc,ref,b):
 rows=[]
 for r in rs:
  key=(r['family'],r['seed'],tuple(r['history']))
  if key not in _RAW:_RAW[key]=raw(r,doc,ref,b)
  if _RAW[key] is not None:rows.append(_RAW[key])
 out={}
 for k in (0,1,2):
  rr=[r for r in rows if r['k']==k];ct=Counter(r['family'] for r in rr)
  if not rr:continue
  dat=[]
  for r in rr:
   d,f,s=r['z'][spec['mode']]['delta'];w=1/ct[r['family']]
   dat.append((r['x'],[d,f+s],w) if spec['gate']=='GAUSS' else (r['desc'],[d,f,s],w))
  out[str(k)]=fit(dat,['GEOM_RESCUE']) if spec['gate']=='GAUSS' else fit_cat(dat,spec['cell'])
 return out
def score(model,s,seed,a,spec):
 m=model.get(str(s['k']))
 if m is None or spec['gate']=='NONE':return None
 if spec['gate']=='GAUSS':
  d,c=predict(m,gate_x(s,seed,a))[0];return dict(gain=float(d-PRICE*c),payoff=float(d),cost=float(c))
 z=predict_cat(m,descriptors(s,seed,a));g=conditional(z['p'],DVAL,z['f'],z['s'],spec['gate'])
 if spec['gate']=='FEP':g+=PRICE*context(s,seed)[6]
 return dict(z,gain=float(g))
def callback(s,seed,spec,model,doc,ref,b,state):
 go,a=base(s,seed,doc,ref,b);k=s['k'];posterior=None;trigger=False
 if state.get('rescue'):
  # Exactly one override. NEXT follows the ordinary frozen policy at later stages.
  if spec['mode']=='FULL':go=k<4
 elif not go and k<4:
  posterior=score(model,s,seed,a,spec);trigger=posterior is not None and posterior['gain']>0.
  if trigger:state['rescue']=True;go=True
 return bool(go),int(a),posterior,bool(trigger)
def choose(model,r,spec,doc,ref,b):
 st={}
 for k in STAGES:
  go,a,_,_=callback(r['stages'][str(k)],r['seed'],spec,model,doc,ref,b,st)
  if not go:return k,a,bool(st.get('rescue'))
 raise AssertionError('no stop')
