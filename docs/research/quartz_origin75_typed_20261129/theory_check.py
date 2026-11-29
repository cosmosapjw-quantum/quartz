from itertools import product
from fractions import Fraction as F
I=[(l,u) for l in range(-1,2) for u in range(l,2)]
n=0
for xs in product(I,repeat=3):
 L=max(-u for l,u in xs);U=max(-l for l,u in xs)
 for vs in product(*(range(l,u+1) for l,u in xs)):
  assert L<=max(-v for v in vs)<=U;n+=1
 for j,(l,u) in enumerate(xs):
  for a,b in I:
   if not l<=a<=b<=u:continue
   z=list(xs);z[j]=(a,b);assert L<=max(-y for x,y in z)<=max(-x for x,y in z)<=U
m=0
for a,b,c,d in product(range(1,5),repeat=4):
 p=[F(a,5),1-F(a,5)];g=[F(b,5),F(c,5)];base=int(p[1]>p[0]);ev=F(0);mart=[F(0),F(0)]
 for z in (0,1):
  x=[v if z else 1-v for v in g];q=sum(w*v for w,v in zip(p,x));r=[w*v/q for w,v in zip(p,x)]
  ev+=q*(max(r)-r[base]);mart=[u+q*v for u,v in zip(mart,r)]
 assert mart==p and ev>=0;m+=1
print('interval exact assignments',n,'finite regret martingale',m)
