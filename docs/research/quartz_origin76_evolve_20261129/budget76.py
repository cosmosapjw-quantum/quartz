"""Frozen C0 readout plus ordered native instructions and deterministic visit-price proxy."""
from plan76 import P,D,T,read
import sys,math,bisect,numpy as np
sys.path.insert(0,str(P))
from typed75 import ent,U
FEATURES=('GAP','SUSC','JSD','GEOM','PREC','LATE')
NATIVE=('CLIP','SHRINK','PRIOR','FISH','RESID','NOVEL','FOCUS','FRONT','RETAIN','VOTE')
GENES=(*FEATURES,'DUAL',*NATIVE)
def c0(pre,doc):return ent.decide(pre,doc,'C0')
def feat(pre,z):
 safe=set(pre['safe']);es=[r for r in pre['edges'] if r[0] in safe];bd={m:(l,u) for m,l,u in pre['bounds']}
 qs=sorted([max(bd[m][0],min(bd[m][1],w/n)) for m,n,w,p in es if n],reverse=True)
 gap=1-(qs[0]-qs[1])/2 if len(qs)>1 else 1.
 v=np.asarray(z['mean'] if not z['fallback'] else qs or [0.])
 pi=ent.soft(v/.1);susc=float((1-pi@pi)/(1-1/len(pi))) if len(pi)>1 else 1.
 p=np.array([e[3] for e in es]);p=p/p.sum() if p.sum()>0 else np.ones(len(p))/len(p)
 n=np.array([e[1] for e in es],dtype=float);n=n/n.sum();m=(p+n)/2
 def kl(a):
  i=a>0;return float(a[i]@np.log(a[i]/m[i]))
 js=(kl(p)+kl(n))/(2*math.log(2))
 ms=[pre['incumbent'],*dict(pre['targets']).values()];g=dict(pre['geometry'])
 geom=max((sum(g[m][:6]) for m in ms),default=0);geom=geom/(1+geom)
 if not z['fallback']:
  p0=np.asarray(z['prior']);mu=p0@U;prec=float(max(p0@((U-mu)**2)))
 else:prec=float(np.mean([1/(1+r[1]) for r in es]))
 f=dict(zip(FEATURES,[gap,susc,js,geom,prec,len(pre['history'])/49]))
 return {k:float(min(1,max(0,v))) for k,v in f.items()}
def ranks(f,reference):
 return {k:(bisect.bisect_left(reference[k],f[k])+bisect.bisect_right(reference[k],f[k]))/(2*len(reference[k])) for k in FEATURES}
def choose(pre,doc,ref,cfg,lam):
 z=c0(pre,doc);f=feat(pre,z);rank=ranks(f,ref);g=cfg['genes'];k=[x for x in g if x in FEATURES] or ['GAP']
 dif=sum(rank[x] for x in k)/len(k);target=cfg['target']
 n=max(4,min(16,round(target+8*(dif-lam)))) if cfg['adaptive'] else target
 return dict(visits=n,genes=g,anchor=z['chosen'],features=f,ranks=rank,difficulty=dif,price=lam,projection=z.get('projection'),fallback=z['fallback'])
def update(cfg,lam,visits):
 return max(0.,min(1.,lam+.2*(visits-cfg['target'])/cfg['target'])) if cfg['adaptive'] and 'DUAL' in cfg['genes'] else lam
def readout(r,c):
 if c['visits']==4:return c['anchor']
 m=r['move'];anchor=c['anchor'];es={m:(n,w,p) for m,n,w,p in r['allocation65']['edges']};bd={m:(l,u) for m,l,u in r['partial']['bounds']}
 def q(m):
  n,w,p=es[m];l,u=bd[m];return max(l,min(u,w/n if n else 0.))
 for g in c['genes']:
  if g=='VOTE':m=r['allocation65']['fallback']
  if g=='RETAIN' and q(m)-q(anchor)<=.1:m=anchor
 return m
def config(genes=(),target=8,adaptive=True):
 g=list(genes);assert len(g)<=7 and len(set(g))==len(g) and all(v in GENES for v in g) and 4<=target<=16
 return dict(genes=g,target=target,adaptive=adaptive)
