from fractions import Fraction as F
from itertools import product
import math
n=0
for a,b in product(range(1,5),repeat=2):
 p=[F(a,5),1-F(a,5)]
 g=[F(b,5),1-F(b,5)]
 for h in (F(1,9),F(1,2),F(3,4)):
  for e in (F(1,10),F(1,3),F(2,3)):
   q=sum(x*y for x,y in zip(p,g));m=(1-e)*q+e*h;r=(1-e)*q/m
   pg=[x*y/q for x,y in zip(p,g)];pm=[x*((1-e)*y+e*h)/m for x,y in zip(p,g)]
   assert pm==[r*x+(1-r)*y for x,y in zip(pg,p)] and sum(pm)==1
   kl=lambda q,p:sum(float(x)*math.log(float(x/y)) for x,y in zip(q,p))
   assert kl(pm,p)<=float(r)*kl(pg,p)+1e-14
   n+=1
# exact finite binary channels, posterior martingale, restricted recourse.
m=0
for a,b,c,h in product(range(1,5),repeat=4):
 p=[F(a,5),1-F(a,5)];G=[F(b,5),F(c,5)];H=F(h,5);e=F(1,5);B=0 if p[0]>=p[1] else 1
 ev=ab=F(0);mm=[F(0)]*2
 for z in (0,1):
  g=G if z else [1-v for v in G];hh=H if z else 1-H
  l=[(1-e)*v+e*hh for v in g];q=sum(x*y for x,y in zip(p,l));post=[x*y/q for x,y in zip(p,l)]
  rho=(1-e)*sum(x*y for x,y in zip(p,g))/q
  v=q*(max(post)-post[B]);ev+=v;ab+=v*(rho>F(1,2));mm=[x+q*y for x,y in zip(mm,post)]
 assert mm==p and 0<=ab<=ev;m+=1
print('exact mixture identities and KL checks',n,'exact martingale and restricted recourse',m)
