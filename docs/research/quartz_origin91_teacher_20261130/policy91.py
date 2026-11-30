"""Teacher-referenced hierarchical power posterior over discrete payoff and signed own cost."""
from collections import defaultdict,Counter
import paths91
from math import asin,sqrt,pi,isfinite
from rescue88 import descriptors
from early87 import STAGES,context
from selector89 import base
from common91 import teacher_gate,b
PRICE=.01
MODES=('NEXT','FULL')
def empty():return dict(n=[0.]*5,c=[0.]*5)
def add(z,d,c,w):
 assert int(d)==d and -2<=d<=2 and isfinite(c) and w>0
 i=int(d)+2;z['n'][i]+=w;z['c'][i]+=w*c
def distribution(g,l):
 outside=[max(0.,a-b) for a,b in zip(g['n'],l['n'])]
 prior=[.25,.125,1.,.125,.25];A=sum(outside)+sum(prior)
 pp=[(x+a)/A for x,a in zip(outside,prior)]
 alpha=[x+2*p for x,p in zip(l['n'],pp)];N=sum(alpha);p=[x/N for x in alpha]
 cm=[(b+(a-b)/(n+1))/(k+1) for a,b,n,k in zip(g['c'],l['c'],outside,l['n'])]
 m=sum(x*j for x,j in zip(p,range(-2,3)));c=sum(x*y for x,y in zip(p,cm))
 ev=1-p[2];v=(sum(x*j*j for x,j in zip(p,range(-2,3)))-m*m)/(N+1)
 return dict(p=p,cost=cm,payoff=m,mean_cost=c,net=sum(x*(j-PRICE*y) for x,j,y in zip(p,range(-2,3),cm)),var=max(0.,v),event=ev,event_var=ev*(1-ev)/(N+1),A=N,mass=sum(l['n']))
def combine(a,b):
 p=[(x+y)/2 for x,y in zip(a['p'],b['p'])]
 cm=[(x*u+y*v)/(x+y) for x,y,u,v in zip(a['p'],b['p'],a['cost'],b['cost'])]
 m=(a['payoff']+b['payoff'])/2;ev=(a['event']+b['event'])/2
 v=(a['var']+b['var'])/2+(a['payoff']-b['payoff'])**2/4
 ve=(a['event_var']+b['event_var'])/2+(a['event']-b['event'])**2/4
 return dict(p=p,cost=cm,payoff=m,mean_cost=(a['mean_cost']+b['mean_cost'])/2,net=(a['net']+b['net'])/2,var=v,event=ev,event_var=ve,A=min(a['A'],b['A']),mass=(a['mass']+b['mass'])/2)
def features(s,seed,a,ctx):
 d=descriptors(s,seed,a);g=teacher_gate(s,seed,a,ctx);p0=sum(e[3] for e in s['edges'] if e[0] in s['safe']);p=next(e[3] for e in s['edges'] if e[0]==a)/max(1e-15,p0)
 angle=2*asin(sqrt(max(0.,min(1.,p))))/pi
 return dict(k=int(s['k']),seed=seed,teacher=g,desc=d,fisher=angle)
def cells(f):
 margin,pr,ge,late,exact,H,J,visited=f['desc']
 geo=str((int(ge),int(late),int(exact)))
 info=str((int(f['teacher']>0),int(H>.65),int(margin>.04),int(f['fisher']>.2)))
 return dict(GEO=geo,INFO=info,JOINT=geo+info)
def record(r,ctx):
 a=r['choices']['GEOM'];f=features(r['stages'][str(a['k'])],r['seed'],a['a'],ctx)
 return dict(family=r['family'],episode=r['episode'],geometry=r['geometry'],seed=r['seed'],occ=r['occ'],source=r['source'],f=f,z=r['contrasts'],cost=r.get('collection_nn',0))
def fit(rows):
 ct=Counter((r['family'],o) for r in rows for o in r['occ']);out={}
 for r in rows:
  k=str(r['f']['k']);cs=cells(r['f'])
  for o in r['occ']:
   w=1/ct[r['family'],o]
   for mode in MODES:
    dy,dn=r['z']['FULL_G'][mode]
    t=out.setdefault(o,{}).setdefault(k,{}).setdefault(mode,dict(global_=empty(),local={x:{} for x in cs}))
    add(t['global_'],dy,dn,w)
    for key,v in cs.items():add(t['local'][key].setdefault(v,empty()),dy,dn,w)
 return out
def posterior(model,f,mode,cell,domain):
 if cell=='ADD':return combine(posterior(model,f,mode,'GEO',domain),posterior(model,f,mode,'INFO',domain))
 if domain=='DUAL':
  a=posterior(model,f,mode,cell,'G');t=posterior(model,f,mode,cell,'T')
  return combine(a,t) if a['mass'] and t['mass'] else t if t['mass'] else a
 t=model.get(domain,{}).get(str(f['k']),{}).get(mode)
 return distribution(t['global_'],t['local'][cell].get(cells(f)[cell],empty())) if t else distribution(empty(),empty())
def decide(g,f):
 sp=g['spec'];model=g['model'];vals={}
 if sp['scope']=='PRUNE' and f['teacher']<=0:return 'GEOM',dict(gain=0.,teacher=f['teacher'])
 for mode in (('FULL',) if sp['scope']=='PRUNE' else MODES):
  z=posterior(model,f,mode,sp['cell'],sp['domain']);prior=f['teacher'] if mode=='FULL' else -.01
  strength=sp['prior'];gain=(z['net']*z['mass']+strength*prior)/(z['mass']+strength) if z['mass']+strength>0 else 0.
  if sp['risk']:gain-=sqrt(z['var'])
  vals[mode]=dict(z,gain=gain)
 name=max(['GEOM',*vals],key=lambda a:(vals[a]['gain'] if a!='GEOM' else 0.,a=='GEOM',a=='NEXT'))
 return name,dict(teacher=f['teacher'],post=vals)
def callback(snap,seed,ctx,g,state):
 go,a=base(snap,seed,ctx['doc'],ctx['ref'],b);k=snap['k'];z=None
 if state.get('mode')=='FULL':go=k<4
 elif state.get('mode')=='NEXT':pass
 elif not go and k<4:
  choice,z=decide(g,features(snap,seed,a,ctx))
  if choice!='GEOM':state['mode']=choice;go=True
 return bool(go),int(a),z
def metrics(rows):
 q=defaultdict(list)
 for f,y,n in rows:q[f].append((y,n))
 d=sum(sum(y for y,n in r)/len(r) for r in q.values())/len(q) if q else 0.
 c=sum(sum(n for y,n in r)/len(r) for r in q.values())/len(q) if q else 0.
 return dict(d=d,cost=c,net=d-PRICE*c,families=len(q),episodes=sum(map(len,q.values())))
