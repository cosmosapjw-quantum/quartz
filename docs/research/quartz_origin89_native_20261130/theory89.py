from itertools import product
from fractions import Fraction as F
n=m=0
for a,b,e,f,x,y in product(range(-2,3),range(-2,3),range(3),range(3),range(-2,3),range(-2,3)):
 a,b,e,f,x,y=map(lambda z:F(z,10),(a,b,e,f,x,y))
 if abs(x)>e or abs(y)>f or a-b<=e+f+F(1,100):continue
 assert a+x>b+y+F(1,100);n+=1
for a,b in product(range(-20,21),repeat=2):
 a,b=F(a,10),F(b,10)
 if abs(a)>abs(a-b):assert (a>0)==(b>0);m+=1
print('margin cases',n,'sign cases',m,'PASS')
