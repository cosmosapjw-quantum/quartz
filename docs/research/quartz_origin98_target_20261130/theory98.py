from itertools import product
from fractions import Fraction as F
import json
n=0;strict=0
for x in product(range(-3,4),repeat=4):
 m=sum(x,F(0))/4
 v=sum(max(0,z) for z in x)/4-max(0,m)
 w=(sum(map(abs,x),F(0))/4-abs(m))/2
 assert abs(v-w)<1e-14 and v>=0
 assert (v>0)==(min(x)<0<max(x))
 n+=1;strict+=v>0
# Exact rationals verify option dominance across all 4 outcomes and costs.
q=0
for a,b,c,d in product(range(-2,3),repeat=4):
 x=[F(a,2),F(b,2),F(c,2),F(d,2)]
 g=sum(max(F(0),z) for z in x)/4
 for mask in range(16):
  v=sum(z for i,z in enumerate(x) if mask>>i&1)/4
  assert g>=v;q+=1
print(json.dumps(dict(jensen=n,strict=strict,readout_dominance=q,scope='finite algebra only')))
