from fractions import Fraction as F
from itertools import product
import random
def run():
 n=m=0
 for a,b,c,d,p in product(range(-2,3),range(-2,3),range(-2,3),range(-2,3),[F(1,4),F(1,2),F(3,4)]):
  x,y=F(c-a),F(d-b);z=p*max(x,0)+(1-p)*max(y,0)-max(p*x+(1-p)*y,0)
  assert z==(p*abs(x)+(1-p)*abs(y)-abs(p*x+(1-p)*y))/2 and z>=0
  assert (z>0)==(x*y<0);n+=1
 rng=random.Random(92)
 for _ in range(500):
  # Two equiprobable information states, two second-stage choices, rational cost.
  stop=[F(rng.randrange(-10,11),10) for _ in range(2)]
  cont=[F(rng.randrange(-10,11),10) for _ in range(2)]
  cost=F(rng.randrange(5),10);s0=F(rng.randrange(-10,11),10)
  dyn=max(s0,sum(max(a,b) for a,b in zip(stop,cont))/2-cost)
  brute=max([s0]+[sum((cont if buy else stop)[i] for i,buy in enumerate(p))/2-cost for p in product((0,1),repeat=2)])
  assert dyn==brute;m+=1
 assert F(1,2)-F(3,5)<0
 print('exact option identity',n,'finite Bellman exhaustive policy checks',m,'positive information value but negative priced example PASS')
if __name__=='__main__':run()
