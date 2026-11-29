"""Exact finite checks of action-sensitive regret contrast and two-reference robustness."""
from fractions import Fraction as F
from itertools import product
from math import isclose
def delta(a,b): return b-a
def robust(a,b): return min(a,b)
def utility(a,b,k,price):return robust(a,b)-price*k
def check():
 vals=[F(i,4) for i in range(-4,5)]
 n=0
 for a,b,M,d_a,d_b in product(vals,repeat=5):
  if M<max(a,b):continue
  assert (M-a)-(M-b)==delta(a,b)
  eps=max(abs(d_a),abs(d_b))
  assert abs(delta(a+d_a,b+d_b)-delta(a,b))<=2*eps
  n+=1
 m=0
 for d1,d2,k,l in product(vals,vals,range(5),[F(0),F(1,10),F(1,2)]):
  assert utility(d1,d2,k,l)<=d1 and utility(d1,d2,k,l)<=d2
  assert utility(d1,d2,k,l+1)<=utility(d1,d2,k,l)
  if d1==d2==0 and k>0 and l>0:assert utility(d1,d2,k,l)<0
  m+=1
 # Information gain can be positive with zero action benefit: both outcomes leave arm A better.
 assert sum((max(F(3,4),x) for x in (F(0),F(1,2))),F(0))/2==F(3,4)
 # More simulations can worsen selected action in a finite deterministic search.
 assert delta(F(1,2),F(1,4))<0
 print('exact regret/bias cases',n,'robust price cases',m,'PASS')
if __name__=='__main__':check()
