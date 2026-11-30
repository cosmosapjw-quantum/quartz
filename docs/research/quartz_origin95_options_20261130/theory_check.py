from fractions import Fraction as F
from itertools import product
import math,json
n=0
for xs in product((-1,1),repeat=8):
 U=[xs[i:i+2] for i in range(0,8,2)]
 v=max(sum(row[a] for row in U) for a in (0,1))/4
 for m in range(1,15):
  A=[i for i in range(4) if m>>i&1];B=[i for i in range(4) if not m>>i&1]
  q=sum(max(sum(U[i][a] for i in group) for a in (0,1)) for group in (A,B))/4
  assert q>=v;n+=1
u=[(1 if a^b else -1,0) for a,b in product((0,1),repeat=2)]
assert sum(max(0,x[0]) for x in u)/4==.5
for axis in (0,1):
 assert sum(max(sum(u[i][j] for i in range(4) if (i>>(1-axis))&1==bit) for j in (0,1)) for bit in (0,1))==0
c=0
for y in product((-2,0,2),repeat=4):
 for costs in product((0,1),repeat=4):
  ix=[i for i,x in enumerate(y) if x]
  lhs=F(sum(y),4)-F(sum(costs),400)
  rhs=(F(len(ix),4)*F(sum(y[i] for i in ix),len(ix)) if ix else 0)-F(sum(costs),400)
  assert lhs==rhs;c+=1
q=[-.2,0,.7];rho=[.2,.3,.5];tau=.13
Z=sum(r*math.exp(v/tau) for r,v in zip(rho,q));p=[r*math.exp(v/tau)/Z for r,v in zip(rho,q)]
obj=sum(x*v-tau*x*math.log(x/r) for x,v,r in zip(p,q,rho))
assert abs(obj-tau*math.log(Z))<1e-12
print(json.dumps(dict(tower_cases=n,hurdle_cases=c,xor_gain=.5,gibbs_error=abs(obj-tau*math.log(Z)),scope='finite enumeration; not adaptive tree theorem')))
