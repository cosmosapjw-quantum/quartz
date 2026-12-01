from fractions import Fraction as F
import random,itertools
from paths107 import *
rng=random.Random(107)
def val(w,d,c):
 s=sum(w);groups={}
 for wi,di,ci in zip(w,d,c):
  a,b=groups.get(ci,(F(0),F(0)));groups[ci]=(a+wi,b+wi*di)
 assert sum(b for a,b in groups.values())==sum(a*b for a,b in zip(w,d))
 return sum(max(b,0) for a,b in groups.values())/s
for i in range(5000):
 w=[F(rng.randrange(1,20)) for _ in range(12)];d=[F(rng.randrange(-200,201),100) for _ in w]
 p=[rng.randrange(3) for _ in w];q=[(a,rng.randrange(4)) for a in p]
 free=max(sum(a*b for a,b in zip(w,d))/sum(w),0)
 a=val(w,d,p);b=val(w,d,q);c=val(w,d,list(range(len(w))))
 assert free<=a<=b<=c
 assert c-free==(sum(x*abs(y) for x,y in zip(w,d))/sum(w)-abs(sum(x*y for x,y in zip(w,d))/sum(w)))/2
for b,r,t,s in itertools.product(range(-2,3),repeat=4):
 a=max(b,r,t);bb=max(a,s)
 for u in (b,r,t,s):
  assert u-a==(bb-a)-(bb-u)
  assert u-a-F(1,10)<=bb-a-F(1,10)
assert val([F(1)]*4,[F(1),F(-1),F(-1),F(1)],[0,0,1,1])==0
assert val([F(1)]*4,[F(1),F(-1),F(-1),F(1)],[0,1,0,1])==0
assert val([F(1)]*4,[F(1),F(-1),F(-1),F(1)],list(range(4)))==F(1,2)
write(D/"THEORY_CHECK107.json",dict(partition_cases=5000,oracle_cases=625,xor_joint="1/2",wolfram_mean_identity=0,scope="Exact rational finite checks; model not population guarantee."))
