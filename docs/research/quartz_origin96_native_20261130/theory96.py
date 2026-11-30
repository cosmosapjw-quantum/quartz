from fractions import Fraction as F
from itertools import product
import json
n=0
# exact projected linear and covariance forms
for a,b,c,d,e,f in product(range(-2,3),repeat=6):
 x=[F(a),F(b)];M=[[F(c),F(d)],[F(e),F(f)]];v=[F(1),F(-4,25)]
 y=[sum(x[i]*M[i][j] for i in range(2)) for j in range(2)]
 beta=[sum(M[i][j]*v[j] for j in range(2)) for i in range(2)]
 assert sum(y[i]*v[i] for i in range(2))==sum(x[i]*beta[i] for i in range(2));n+=1
m=0;stable=0
for u in product(range(-2,3),repeat=3):
 for e in product((-1,0,1),repeat=3):
  q=[a+b for a,b in zip(u,e)];j=max(range(3),key=lambda i:(q[i],-i));assert max(u)-u[j]<=2
  if all(q[j]-q[i]>2 for i in range(3) if i!=j):assert u[j]==max(u);stable+=1
  m+=1
print(json.dumps(dict(projection=n,approx_argmax=m,certified_margin=stable,scope='exact finite checks; fitted model utility only')))
