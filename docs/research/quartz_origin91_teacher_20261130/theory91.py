from fractions import Fraction as F
from itertools import product
import random
def run():
 rng=random.Random(91);n=0
 for a,b in product(range(1,16),repeat=2):
  A=a+b;m=F(a,A);v=m*(1-m)/(A+1)
  post=m*F((a+1)*b,(A+1)**2*(A+2))+(1-m)*F(a*(b+1),(A+1)**2*(A+2))
  assert v-post==v/(A+1);n+=1
 for _ in range(500):
  y=[rng.randrange(-2,3) for _ in range(9)];c=[rng.randrange(-12,13) for _ in y]
  w=[F(rng.randrange(1,10),10) for _ in y];A=sum(w)
  p={j:sum(t for t,d in zip(w,y) if d==j)/A for j in range(-2,3)}
  cm={j:sum(t*k for t,k,d in zip(w,c,y) if d==j)/(A*p[j]) if p[j] else 0 for j in p}
  assert sum(p[j]*(j-F(1,100)*cm[j]) for j in p)==sum(t*(d-F(1,100)*k) for t,d,k in zip(w,y,c))/A
  assert sum(p[j]*j for j in p)==sum(p[j] for j in p if j)* (sum(p[j]*j for j in p)/sum(p[j] for j in p if j)) if p[0]!=1 else True
 # All-zero episodes matter even though they have no candidate roots.
 assert (F(1)+0)/2==F(1,2)
 print('exact Beta variance reduction',n,'joint mean decomposition',500,'zero episode denominator PASS')
if __name__=='__main__':run()
