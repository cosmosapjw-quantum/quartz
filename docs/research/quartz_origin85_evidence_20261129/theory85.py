from fractions import Fraction as F
from itertools import product
n=m=0
for a,b,c,h1,h2 in product(range(1,5),range(-3,4),range(1,5),range(-3,4),range(-3,4)):
 d=a*c-b*b
 if d<=0:continue
 j1=F(h1*h1,a);s=c-F(b*b,a);r=h2-F(b*h1,a);j=j1+r*r/s
 direct=F(c*h1*h1-2*b*h1*h2+a*h2*h2,d)
 assert j==direct and j>=j1;n+=1
for x,y,u,v,j in product(range(-2,3),range(-2,3),range(-2,3),range(-2,3),[F(0),F(1,4),F(1),F(4)]):
 k=x*x+u*u;l=y*y+v*v;c=x*y+u*v;den=1+j*k
 p=k-j*k*k/den;q=l-j*c*c/den;s=c-j*k*c/den
 assert p>=0 and q>=0 and p*q-s*s>=0 and k-p>=0 and l-q>=0 and (k-p)*(l-q)==(c-s)**2;m+=1
assert F(1,1)+0==1
print('nested Schur information',n,'rank-one PSD',m,'PASS')
