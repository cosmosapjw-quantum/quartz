from fractions import Fraction as F
from itertools import product
n=j=k=0
for d,f,r in product(range(-2,3),range(-12,13),range(0,5)):
 for l in map(F,['0','.002','.005','.01','.02','.04']):
  a=d-l*(f+r);x=d-l*f
  assert a==x-l*r and max(-l*r,a)==max(0,x)-l*r
  if d==0 and f+r<0 and l>0:assert a>0
  n+=1
for w1,w2,c1,c2 in product(range(-2,3),range(-2,3),range(5),range(5)):
 for l1,l2 in ((F(0),F(1,4)),(F(1,4),F(1,2)),(F(0),F(1))):
  opts=[(w1,c1),(w2,c2)]
  a=max(opts,key=lambda z:(z[0]-l1*z[1],-z[1]));b=max(opts,key=lambda z:(z[0]-l2*z[1],-z[1]))
  assert a[1]>=b[1];j+=1
for m0,x1,x2 in product(range(-3,4),repeat=3):
 for w1,w2 in product((F(1,3),F(1,2),F(1)),repeat=2):
  nn=w1+w2;m=(w1*x1+w2*x2)/nn;S=w1*(x1-m)**2+w2*(x2-m)**2
  kk=2+nn;mm=(2*m0+nn*m)/kk
  assert mm==(2*m0+w1*x1+w2*x2)/kk
  assert S+2*nn*(m-m0)**2/kk==2*(m0-mm)**2+w1*(x1-mm)**2+w2*(x2-mm)**2
  k+=1
print('signed cost',n,'monotone price',j,'NIG scatter',k,'PASS')
