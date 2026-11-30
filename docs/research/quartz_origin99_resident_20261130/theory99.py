from fractions import Fraction as F
from itertools import product
import json
n=skip=0
for nb,nr in product(range(0,9),repeat=2):
 for wb in range(-nb,nb+1):
  for wr in range(-nr,nr+1):
   k=2
   lb=F(wb-k,nb+k);ur=F(wr+k,nr+k)
   for db,dr in product(range(-k,k+1),repeat=2):
    qb=F(wb+db,nb+k);qr=F(wr+dr,nr+k)
    assert F(wb-k,nb+k)<=qb<=F(wb+k,nb+k)
    assert F(wr-k,nr+k)<=qr<=ur
    if lb>=ur:
     assert not qr>qb;skip+=1
    if nb:assert qb-F(wb,nb)==F(k,nb+k)*(F(db,k)-F(wb,nb))
    n+=1
print(json.dumps(dict(exact_cases=n,certified_cases=skip,scope='integer bounded sums, k=2; exact rational proof supports all real sums; finite test is not a minimax or FP certificate')))
