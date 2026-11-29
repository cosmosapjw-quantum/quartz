"""Full-cost predictive posterior and prefix-only readout."""
import math,collections
from paths82 import P81
from policy81 import evidence,context
PREFIX=('P_Q','P_VOTE','P_PRIOR','P_CHALL')
def priced(d,f,r,price,accept):return (d-price*f if accept else 0.)-price*r
def posterior(vals,prior=0.,k0=2.):
 # NIG alpha0=2,beta0=1. Fractional likelihood, not iid samples.
 n=sum(w for x,w in vals);k=k0+n
 if not n:return float(prior),1./k0
 bar=sum(x*w for x,w in vals)/n
 S=sum(w*(x-bar)**2 for x,w in vals)
 m=(k0*prior+n*bar)/k
 a=2+n/2;b=1+S/2+k0*n*(bar-prior)**2/(2*k)
 return m,b/((a-1)*k)
def prefix_move(pre,anchor,name):
 assert anchor in pre['safe'] and name in PREFIX
 edges={m:(n,w,p) for m,n,w,p in pre['edges'] if m in pre['safe']}
 bd={m:(l,u) for m,l,u in pre['bounds']}
 def q(m):
  n,w,p=edges[m];l,u=bd[m];return max(l,min(u,w/n if n else 0.))
 visited=[m for m in edges if edges[m][0]>0]
 if name=='P_PRIOR':return max(edges,key=lambda m:(edges[m][2],-m))
 if name=='P_VOTE':return max(edges,key=lambda m:(edges[m][0],-m))
 if name=='P_CHALL':visited=[m for m in visited if m!=anchor]
 return max(visited,key=lambda m:(q(m),edges[m][0],-m)) if visited else anchor
def weighted(rs,arm):
 rs=[r for r in rs if arm in r['arms']];ct=collections.Counter(r['family'] for r in rs)
 return [(r['arms'][arm],1/ct[r['family']]) for r in rs]
def estimate(xs,arm,bi,price,payoff_only=False):
 inside=weighted([r for r in xs if r['bin']==bi],arm)
 outside=weighted([r for r in xs if r['bin']!=bi],arm)
 # Non-overlapping context data used for empirical prior; family overlap remains a caveat.
 def value(z):return z[1][0]-(0 if payoff_only else price)*z[2][0]
 def mean(vals,default=0.):return sum(x*w for x,w in vals)/sum(w for x,w in vals) if vals else default
 mass=[1.]*5;meanx=[0.];var=[0.];cost=mean([(z[3],w) for z,w in inside],mean([(z[3],w) for z,w in outside],4.))
 for z,w in inside:mass[z[0]]+=w
 for y in range(1,5):
  prior=mean([(value(z),w) for z,w in outside if z[0]==y])
  m,v=posterior([(value(z),w) for z,w in inside if z[0]==y],prior)
  meanx.append(m);var.append(v)
 return dict(py=[v/sum(mass) for v in mass],mean=meanx,var=var,cost=cost,n=len(inside),families=sum(w for _,w in inside))
def fit(xs,arms,price,payoff_only=False):
 return [{a:estimate(xs,a,bi,price,payoff_only) for a in sorted(arms) if a!='C0'} for bi in range(4)]
def select(table,price,k):
 def val(a):
  z=table[a];return sum(p*max(0,m-k*math.sqrt(v)) for p,m,v in zip(z['py'],z['mean'],z['var']))-price*z['cost']
 return min(['C0',*table],key=lambda a:(-round(val(a) if a!='C0' else 0,12),a!='C0',a))
def accept(m,bi,arm,y):
 if arm=='C0' or y==0:return False
 z=m['posterior'][bi][arm];return z['mean'][y]-m['k']*math.sqrt(z['var'][y])>0
