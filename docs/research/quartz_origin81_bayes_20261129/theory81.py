from fractions import Fraction as F
from itertools import product
# Binary actor decision tree depth 2, two choices at each actor node, fixed opponent absorbed into edges.
def main():
 checks=0
 for terminal in product((-1,0,1),repeat=4):
  for costs in product((0,F(1,4)),repeat=6):
   for pi in product((0,1),repeat=3):
    v=[None,terminal[pi[1]]-costs[2+pi[1]],terminal[2+pi[2]]-costs[4+pi[2]]]
    v[0]=v[1+pi[0]]-costs[pi[0]]
    for pp in product((0,1),repeat=3):
     k=1+pp[0];leaf=(k-1)*2+pp[k];a=v[k]-costs[pp[0]]-v[0];b=terminal[leaf]-costs[2*k+pp[k]]-v[k]
     diff=terminal[leaf]-costs[pp[0]]-costs[2*k+pp[k]]-v[0]
     assert diff==a+b and diff>=-2*max(0,-a,-b);checks+=1
 # Two posterior predictive observations, rational mixtures and signed contrasts.
 j=0
 for k in range(11):
  q=F(k,10)
  for m1,m2 in product([F(i,4) for i in range(-8,9)],repeat=2):
   m=q*m1+(1-q)*m2;post=q*max(0,m1)+(1-q)*max(0,m2)
   assert post>=max(0,m)
   assert post-max(0,m)==(q*abs(m1)+(1-q)*abs(m2)-abs(m))/2
   assert post-max(0,m)<=q*abs(m1-m)+(1-q)*abs(m2-m)
   j+=1
 # Dirichlet moments directly using E[p_i p_j].
 d=(-2,-1,0,1,2);n=0
 for alpha in product(range(1,5),repeat=5):
  A=sum(alpha);m=sum(F(a*x,A) for a,x in zip(alpha,d));v=(sum(F(a*x*x,A) for a,x in zip(alpha,d))-m*m)/(A+1)
  second=sum(F(alpha[i]*(alpha[k]+(i==k))*d[i]*d[k],A*(A+1)) for i in range(5) for k in range(5))
  assert v==second-m*m and v>=0
  if m>0 and m*m>4*v:assert v/(v+m*m)<F(1,5)
  n+=1
 print('performance difference cases',checks,'Jensen cases',j,'Dirichlet cases',n,'PASS')
if __name__=='__main__':main()
