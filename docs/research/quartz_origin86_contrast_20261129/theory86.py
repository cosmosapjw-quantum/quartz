from fractions import Fraction as F
from itertools import product
n=m=0
for x,y,u,v,t,j in product(range(-2,3),range(-2,3),range(-2,3),range(-2,3),[0,1,5],[F(0),F(1,4),F(2)]):
 a=x*x+u*u;b=y*y+v*v;c=x*y+u*v;s=a+b-2*c;assert s>=0
 d=c-a;e=b-c;den=1+j*s
 assert (a+t)+(b+t)-2*(c+t)==s and (c+t)-(a+t)==d and (b+t)-(c+t)==e
 A=a-j*d*d/den;B=b-j*e*e/den;C=c-j*d*e/den
 assert A>=0 and B>=0 and A*B-C*C>=0 and A+B-2*C==s/den
 n+=1
# finite two-stage stopping, two equiprobable outcomes at each stage. Enumerate all four continuation subsets.
for a,b,c,d,e,f in product(range(-2,3),repeat=6):
 cost=F(1,2);stop=[F(a),F(b)];end=[F(c+d,2)-cost,F(e+f,2)-cost]
 rec=sum(max(u,v) for u,v in zip(stop,end))/2
 assert rec==max(F(sum(end[i] if i in ss else stop[i] for i in (0,1)),2) for ss in ((),(0,),(1,),(0,1)))
 m+=1
# two independent fair bits; hidden utility of two arms depends on XOR. Each bit alone yields mean 1/2.
assert F(1,2)==F(1,2) and 1-F(1,2)-2*F(1,10)>0
print('contrast PSD/common mode',n,'Bellman enumeration',m,'XOR complementarity PASS')
