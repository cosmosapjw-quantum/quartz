from fractions import Fraction as F
from itertools import product
a=b=c=d=0
for v1,v2,e1,e2 in product(range(-3,4),repeat=4):
 v=[v1,v2];h=[v1+e1,v2+e2];e=max(abs(e1),abs(e2));j=max(range(2),key=lambda i:h[i]);assert max(v)-v[j]<=2*e;a+=1
for p in [F(i,8) for i in range(9)]:
 for x,y,z,w in product(range(-2,3),repeat=4):
  assert p*max(x,y)+(1-p)*max(z,w)>=max(p*x+(1-p)*z,p*y+(1-p)*w);b+=1
for x,y,u,v,l in product(range(-2,3),range(-2,3),range(-2,3),range(-2,3),[F(0),F(1,5),F(1)]):
 A=x*x+u*u;B=y*y+v*v;C=x*y+u*v
 assert A-2*l*C+l*l*B==(x-l*y)**2+(u-l*v)**2>=0;c+=1
for x,y,w,t in product(range(-2,3),range(-2,3),[F(1,2),F(1)],range(-3,4)):
 L=1+w*x*x;M=w*x*y/L;const=w*y*y-L*M*M
 assert t*t+w*(y-x*t)**2==L*(t-M)**2+const and const>=0;d+=1
print('regret',a,'Jensen',b,'covariance',c,'square',d,'PASS')
