"""Finite stage option policy. Each target is a realized continuation of a frozen deeper policy, not a clairvoyant maximum."""
import paths92
from common92 import base_decision,teacher_gate
from early87 import STAGES,gate_x
from math import asin,sqrt,pi,isfinite
PRICE=.01;N=20;EARLY=(0,1,2)
def vector(s,seed,a,prev):
 x=gate_x(s,seed,a);assert len(x)==43
 geom=sum(x[37:43])/6.;p=max(0.,min(1.,x[27]))
 return [*x[:13],x[26],x[27],geom,2*asin(sqrt(p))/pi,x[8]*geom,x[6]*x[5],float(prev is not None and prev!=a)]
def dot(w,x):
 assert len(w)==len(x)==N
 return sum(a*b for a,b in zip(w,x))
def score(g,k,x,prev,a,active):
 c=dot(g['buy'][EARLY.index(k)],x)
 r=dot(g['retain'][EARLY.index(k)],x) if active and g['spec']['retain'] and prev is not None and prev!=a else 0.
 return c,r
def choose(g,k,a,prev,active,basego,teacher,x):
 if k==4:return False,a,active,0.,0.
 c,r=score(g,k,x,prev,a,active)
 if not active:
  go=basego or (teacher>0 if g['spec']['init']=='TEACHER' else c>0)
  return go,a,active or (go and not basego),c,r
 keep=prev is not None and prev!=a and g['spec']['retain'] and r>0
 go=c>max(0.,r) if keep else c>0
 return go,(prev if keep and not go else a),True,c,r
def callback(g,s,seed,ctx,state):
 go,a=base_decision(s,seed,ctx);k=s['k'];prev=state['prev'];active=state['active']
 x=vector(s,seed,a,prev) if k!=4 else []
 t=teacher_gate(s,seed,a,ctx) if k!=4 and not active and not go and g['spec']['init']=='TEACHER' else 0.
 z,m,flag,c,r=choose(g,k,int(a),prev,active,go,t,x)
 assert m in s['safe'] and (not z or k<4)
 state.update(active=flag,prev=int(a))
 return bool(z),int(m),dict(k=k,base=int(a),basego=bool(go),prev=prev,before=active,after=flag,go=bool(z),move=int(m),gain=c,retain_gain=r,teacher_gain=t)
def native_config(g):
 return dict(teacher=g['spec']['init']=='TEACHER',retention=g['spec']['retain'],buy=g['buy'],retain=g['retain'])
def prepared(r,ctx):
 ss=r['stages'];rd=r['readouts'];seed=r['seed']
 x={str(k):vector(ss[str(k)],seed,rd[str(k)]['a'],rd[str(k)]['prev']) for k in EARLY}
 tg={str(k):teacher_gate(ss[str(k)],seed,rd[str(k)]['a'],ctx) if not rd[str(k)]['go'] else 0. for k in EARLY}
 # Only exact measured terminal labels, separate continuation identity.
 lab={mode:{a:[q[mode]['payoff'],q[mode]['own_nn']] for a,q in r['cont'].items()} for mode in ('GEOM','FULL_G')}
 return dict(family=r['family'],episode=r['episode'],geometry=r['geometry'],seed=seed,occ=r['occ'],source=r['source'],history=r['history'],rd=rd,x=x,tg=tg,labels=lab)
def diff(r,k0,a0,k1,a1,mode):
 x,y=r['labels'][mode][str(a1)],r['labels'][mode][str(a0)]
 return [x[0]-y[0],r['rd'][str(k1)]['nn']-r['rd'][str(k0)]['nn']+x[1]-y[1]]
def run_path(g,r,start=0,active=False):
 for k in STAGES[STAGES.index(start):]:
  s=r['rd'][str(k)];go,a,active,_,_=choose(g,k,s['a'],s['prev'],active,s['go'],r['tg'].get(str(k),0.),r['x'].get(str(k),[]))
  if not go:return k,a
 raise AssertionError('missing stop')
def geom_stop(r):return next((k,r['rd'][str(k)]['a']) for k in STAGES if not r['rd'][str(k)]['go'])
