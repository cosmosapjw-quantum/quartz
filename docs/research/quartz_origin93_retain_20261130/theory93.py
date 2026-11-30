from fractions import Fraction as F
from itertools import product
n=0
for a,b,p,r in product(range(-4,5),range(-4,5),[F(i,4) for i in range(5)],[F(i,4) for i in range(5)]):
 m=p*a+(1-p)*b
 assert max(0,m)-r*m==abs(m)*abs(r-int(m>0))
 assert p*max(0,a)+(1-p)*max(0,b)>=max(0,m)
 n+=1
for b,d,c,N in product(range(1,9),range(1,9),range(1,9),range(1,9)):
 assert (N*d>N*b+c)==(d>b and F(N)>F(c,d-b))
print('exact conditional regret and option inequality',n,'amortization cases',8**4,'PASS')
