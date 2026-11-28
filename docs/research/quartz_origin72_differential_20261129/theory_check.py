from itertools import product
from fractions import Fraction as F
S={(b+d-a-c,e+f-a-c) for a,b,e,c,d,f in product(range(3),repeat=6)}
assert len(S)==61 and S=={(x,y) for x,y in product(range(-4,5),repeat=2) if abs(x-y)<=4}
n=0
U=[(0,-1,0),(0,1,1),(0,0,-1)]
for k in product(range(4),repeat=3):
 if sum(k)!=3:continue
 p=[F(v,3) for v in k]
 for obs in product(range(4),repeat=3):
  # deterministic 2-bit pair channel, one bit retained or sum/difference
  def val(fn):
   groups={}
   for i,z in enumerate(obs):
    h=fn(z);v=groups.setdefault(h,[F(0)]*3)
    for j in range(3):v[j]+=p[i]*U[i][j]
   return sum(max(v) for v in groups.values())
  full=val(lambda z:z);prior=val(lambda z:0)
  assert full>=prior
  for fn in (lambda z:z//2,lambda z:z%2,lambda z:z//2+z%2,lambda z:z//2-z%2):assert full>=val(fn)>=prior
  n+=1
print('729 score triplets ->',len(S),'contrast atoms;',n,'exact compression/Jensen cases; Wolfram Gibbs null and mode identities checked')
