from fractions import Fraction as F
from itertools import product
a=b=c=0
# K=AA^T; Schur update remains PSD including singular K
for x,y,u,v,r,beta in product(range(-2,3),range(-2,3),range(-2,3),range(-2,3),[F(1,4),F(1)],[-2,-1,0,1,2]):
 k=x*x+u*u;l=y*y+v*v;m=x*y+u*v
 den=beta*beta*k+r
 p=k-F(beta*beta*k*k,1)/den;q=l-F(beta*beta*m*m,1)/den;s=m-F(beta*beta*k*m,1)/den
 assert p>=0 and q>=0 and p*q-s*s>=0
 assert k-p>=0 and l-q>=0 and (k-p)*(l-q)==(m-s)**2;a+=1
for x,y,u,v in product(range(-3,4),repeat=4):
 assert F(max(x+u,y+v)+max(x-u,y-v),2)>=max(x,y);b+=1
for x,y,d in product(range(-3,4),repeat=3):
 assert F(max(x+d,y+d)+max(x-d,y-d),2)==max(x,y);c+=1
assert max([0])-max([1,0])==-1
print('Schur PSD/rank',a,'Jensen',b,'common-shift',c,'support-loss counterexample -1 PASS')
