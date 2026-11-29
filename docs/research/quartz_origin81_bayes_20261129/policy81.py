"""Family-weighted generalized Dirichlet posterior, two-stage computation decisions."""
import math,collections
DVAL=(-2,-1,0,1,2)
def moments(alpha):
 A=sum(alpha);assert A>0
 m=sum(d*a for d,a in zip(DVAL,alpha))/A
 v=max(0.,(sum(d*d*a for d,a in zip(DVAL,alpha))/A-m*m)/(A+1))
 return m,v
def accept(y,m,v,k):return y!=0 and m-k*math.sqrt(v)>0
def evidence(r,c,move):
 anchor=c['anchor']
 if move==anchor:return 0
 es={m:(n,w) for m,n,w,p in r['allocation65']['edges']};bd={m:(l,u) for m,l,u in r['partial']['bounds']}
 def q(m):
  n,w=es[m];l,u=bd[m];return max(l,min(u,w/n if n else 0.))
 return 1+2*int(q(move)>q(anchor))+int(es[move][0]>0 and es[anchor][0]>0)
def context(pre,c):return 2*int(c['ranks']['JSD']>=.5)+int(c['ranks']['SUSC']>=.5)
def estimate(xs,arm):
 # Within this cell every observed family contributes total weight 1.
 n=collections.Counter(r['job']['id'] for r in xs)
 alpha=[[0.,0.,1.,0.,0.]]+[[.2]*5 for _ in range(4)]
 cost=4.;weight=1.
 for r in xs:
  a=r['arms'][arm];w=1/n[r['job']['id']];y=a['evidence'];d=a['delta'][0]
  assert d in DVAL and (y!=0 or d==0)
  alpha[y][d+2]+=w;cost+=w*a['extra'];weight+=w
 masses=[sum(v) for v in alpha];total=sum(masses);py=[m/total for m in masses];ms=[moments(v) for v in alpha]
 return dict(alpha=alpha,py=py,mean=[x[0] for x in ms],var=[x[1] for x in ms],cost=cost/weight,n=len(xs),families=len(n))
def fit(xs,arms):
 return [{a:estimate([r for r in xs if r['bin']==b],a) for a in sorted(arms) if a!='C0'} for b in range(4)]
def gain(z,kind,k=2):
 if kind=='PRE':return sum(p*m for p,m in zip(z['py'],z['mean']))
 assert kind in ('MEAN','RISK')
 k=k if kind=='RISK' else 0.
 return sum(p*max(0,m-k*math.sqrt(v)) for p,m,v in zip(z['py'][1:],z['mean'][1:],z['var'][1:]))
def choose(table,price,kind,k=2):
 if price is None:return 'C0'
 z={a:gain(q,kind,k)-price*q['cost'] for a,q in table.items()}
 z['C0']=0.
 return min(z,key=lambda a:(-round(z[a],12),a!='C0',table[a]['cost'] if a!='C0' else 0,a))
def decide_accept(model,kind,bin,arm,y):
 if arm=='C0' or y==0:return False
 if kind=='PRE':return True
 z=model['posterior'][bin][arm]
 return accept(y,z['mean'][y],z['var'][y],model['k'] if kind=='RISK' else 0)
