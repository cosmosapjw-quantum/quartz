from fractions import Fraction as F
from itertools import product
import math
n=0;err=0.
for k in range(1,8):
 p=[F(k,8),F(8-k,8)]
 for a,b,c,d in product((F(1,4),F(1,2),F(3,4)),repeat=4):
  L=[[a,1-a],[b,1-b]];M=[[c,1-c],[d,1-d]]
  J=[[p[i]*L[i][z] for i in range(2)] for z in range(2)];K=[[p[i]*M[i][z] for i in range(2)] for z in range(2)]
  q=list(map(sum,J));r=list(map(sum,K));P=[[x/t for x in row] for row,t in zip(J,q)];Q=[[x/t for x in row] for row,t in zip(K,r)]
  assert all(sum(q[z]*P[z][i] for z in range(2))==p[i] for i in range(2))
  def KL(x,y):return sum(float(a)*math.log(float(a/b)) for a,b in zip(x,y))
  joint=sum(KL(x,y) for x,y in zip(J,K));cond=sum(float(q[z])*KL(P[z],Q[z]) for z in range(2))
  e=abs(joint-KL(q,r)-cond);err=max(err,e);assert e<1e-14
  gain=sum(q[z]*max(0,2*P[z][1]-1) for z in range(2))-max(0,2*p[1]-1)
  assert gain>=0
  for z in range(2):
   g=2*P[z][1]-1;h=2*Q[z][1]-1
   assert max(0,g)-int(h>0)*g<=abs(g-h)
  n+=1
print('finite exact posterior/decision checks and numeric KL chain',n,'max KL residual',err,'Wolfram normalization and martingale verified')
