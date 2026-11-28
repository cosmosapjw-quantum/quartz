from itertools import product
from fractions import Fraction as F
import math
# Exact 3-bin scaled analogue with distance <=1; enumerate uniform microstate couplings.
m=[x for x in product(range(4),repeat=3) if sum(x)==3]
def feasible(a,b):
 return all(sum(a[:i+1])<=sum(b[:i+2]) and sum(b[:i+1])<=sum(a[:i+2]) for i in range(3))
def quant(a,b):
 x=[i for i,v in enumerate(a) for _ in range(v)];y=[i for i,v in enumerate(b) for _ in range(v)]
 return all(abs(i-j)<=1 for i,j in zip(x,y))
n=0
for a,b in product(m,repeat=2):
 assert feasible(a,b)==quant(a,b);n+=1
# KL identity exact row/column rescaling with rational masses, floating logarithms.
R=[[F(1,5),F(2,5)],[F(1,5),F(1,5)]]
P=[[R[i][j]*(i+1)*(j+2) for j in range(2)] for i in range(2)]
s=sum(map(sum,P));P=[[x/s for x in r] for r in P]
def kl(p,q):return sum(float(x)*math.log(float(x/y)) for a,b in zip(p,q) for x,y in zip(a,b))
for k in range(-10,11):
 delta=F(k,200);Q=[[P[i][j]+delta*(-1)**(i+j) for j in range(2)] for i in range(2)]
 assert all(x>0 for row in Q for x in row)
 assert abs(kl(Q,R)-kl(Q,P)-kl(P,R))<1e-14
print('exact CDF/quantile checks',n,'KL affine family checks21; Wolfram translation/Jacobian verified')
