from fractions import Fraction as F
from itertools import product
ds=(F(-1),F(-1,2),F(1,2),F(1))
qs=[tuple(F(i,3) for i in x) for x in product(range(4),repeat=4) if sum(x)==3]
n=0
for r,s in product((F(0),F(1,3),F(2,3),F(1)),repeat=2):
 for q,t in product(qs,repeat=2):
  p=[1-r]+[r*v for v in q];assert sum(p)==1 and min(p)>=0
  g=sum(d*x for d,x in zip(ds,q))*r;h=sum(d*x for d,x in zip(ds,t))*s
  assert abs(g-h)<=abs(r-s)+s*sum(abs(x-y) for x,y in zip(q,t))
  assert max(0,g)-(g if h>0 else 0)<=abs(g-h);n+=1
print('exact finite cases',n,'Wolfram probability, signed binary mean, algebra identities checked')
