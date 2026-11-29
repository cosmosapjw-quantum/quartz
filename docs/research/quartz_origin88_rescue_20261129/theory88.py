from fractions import Fraction as F
from itertools import product
n=m=0
for a,b,c,p,q in product(range(-2,3),range(-2,3),range(-3,4),range(5),range(5)):
 p=F(p,4);r=F(q,4);g=p*a+(1-p)*b-F(c,100)
 opt=max(F(0),g);assert opt-r*g==abs(g)*((1-r) if g>0 else r)
 assert p*(a-F(c,100))+(1-p)*(b-F(c,100))==g
 n+=1
for u,v in product(range(-20,21),repeat=2):
 u,v=F(u,10),F(v,10);loss=max(0,u)-u*int(v>0)
 assert 0<=loss<=abs(v-u);m+=1
# zero mean, nonzero uncertainty does not force value when computation is costly
assert max(F(0),F(1,2)-F(1,10))==F(2,5)
print('deferral mixture and exact regret',n,'sign error bound',m,'PASS')
