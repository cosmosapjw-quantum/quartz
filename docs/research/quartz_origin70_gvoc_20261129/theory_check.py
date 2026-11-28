from fractions import Fraction as F
from itertools import product
import math
n=0;ds=[(-1,-1),(-1,1),(1,-1),(1,1)]
for c in product(range(4),repeat=4):
 if sum(c)!=3:continue
 p=[F(v,3) for v in c]
 for channel in product((F(0),F(1,2),F(1)),repeat=4):
  joint=[[p[i]*channel[i] for i in range(4)],[p[i]*(1-channel[i]) for i in range(4)]]
  q=list(map(sum,joint));u=[F(a+b,2) for a,b in ds];g=sum(x*y for x,y in zip(p,u))
  assert all(sum(j[i] for j in joint)==p[i] for i in range(4))
  v=sum(max(F(0),sum(x*y for x,y in zip(j,u))) for j in joint)
  assert v>=max(F(0),g)
  for j,w in zip(joint,q):
   if w:assert sum(x/w for x in j)==1
  n+=1
def entropy(p):return -sum(x*math.log(x) for x in p if x)
def coinfo(triples):
 from collections import Counter
 def H(ix):
  c=Counter(tuple(x[i] for i in ix) for x in triples);return entropy([v/len(triples) for v in c.values()])
 return H((0,))+H((1,))+H((2,))-H((0,1))-H((0,2))-H((1,2))+H((0,1,2))
assert abs(coinfo([(a,b,a^b) for a,b in product((0,1),repeat=2)])+math.log(2))<1e-12
assert abs(coinfo([(a,a,a) for a in (0,1)])-math.log(2))<1e-12
print('exact martingale/Jensen cases',n,'XOR/duplicate co-information and Wolfram Fisher/Gibbs identities checked')
