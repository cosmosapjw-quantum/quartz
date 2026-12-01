import math,random,json,itertools
from paths103 import *
rng=random.Random(103); err=0.; cases=0
# Direct Simpson quadrature versus closed form including positive m.
for m,s in itertools.product((-2.,-.3,0.,.3,2.),(.05,.2,1.)):
 z0=-m/s
 ref=0.
 if z0<10:
  lo=max(-10.,z0);dx=(10-lo)/20000
  for j in range(20001):
   z=lo+j*dx;ref+=(1 if j in (0,20000) else 4 if j%2 else 2)*max(0,m+s*z)*math.exp(-z*z/2)/math.sqrt(2*math.pi)
  ref*=dx/3
 g=s*math.exp(-.5*(m/s)**2)/math.sqrt(2*math.pi)+.5*m*math.erfc(-m/s/math.sqrt(2))
 err=max(err,abs(g-ref));assert abs(g-ref)<1e-10;cases+=1
# Schur identity independent 2x2 inverse; positive-definite examples.
es=0.
for _ in range(5000):
 a,d=rng.uniform(.1,2),rng.uniform(.1,2);b=rng.uniform(-.9,.9)*math.sqrt(a*d);p,q=rng.uniform(-1,1),rng.uniform(-1,1)
 full=(d*p*p-2*b*p*q+a*q*q)/(a*d-b*b)
 diff=q*q/d; add=(p-b*q/d)**2/(a-b*b/d)
 es=max(es,abs(full-diff-add));assert math.isclose(full,diff+add,rel_tol=1e-12,abs_tol=1e-12)
# Exact telescoping for exhaustive finite history MDP fixture.
base={0:0,1:0,2:0}; terminal={3:1.,4:-1.,5:0.,6:1.}
nexts={0:[1,2],1:[3,4],2:[5,6]}; costs={0:[.01,.03],1:[.01,.04],2:[.01,.02]}
v=dict(terminal)
for h in [2,1,0]:v[h]=v[nexts[h][0]]-costs[h][0]
for acts in itertools.product(range(2),repeat=3):
 h=0;adv=0.;c=0.
 while h in nexts:
  a=acts[h];g=nexts[h][a];adv+=v[g]-costs[h][a]-v[h];c+=costs[h][a];h=g
 assert math.isclose(v[h]-c-v[0],adv,abs_tol=1e-12)
write(D/'THEORY_CHECK103.json',dict(positive_part_cases=cases,quadrature_error=err,schur_cases=5000,schur_max_error=es,telescoping_policies=8,scope='finite independent algebra/analytic comparisons, same-context; no native reviewer'))
