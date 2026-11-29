from fractions import Fraction as F
from itertools import product
n=0
for p,c,d in product([F(i,8) for i in range(9)],range(5),range(5)):
 assert p*c*c+(1-p)*d*d-(p*c+(1-p)*d)**2==p*(1-p)*(c-d)**2>=0;n+=1
m=0
for u,v,c,d in product(range(4),repeat=4):
 for a,b in ((F(0),F(1,2)),(F(1,2),F(1)),(F(1),F(2))):
  costs=[c,d];vals=[u,v]
  i=max(range(2),key=lambda i:(vals[i]-a*costs[i],-costs[i]))
  j=max(range(2),key=lambda i:(vals[i]-b*costs[i],-costs[i]))
  assert costs[i]>=costs[j];m+=1
print('exact variance',n,'finite global maximizer monotone demand',m)
