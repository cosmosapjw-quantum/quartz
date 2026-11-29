from fractions import Fraction as F
from itertools import product
def main():
 n=0
 for a,b,c,d in product((-1,0,1),repeat=4):
  ds=[a-b,c-d];D=F(sum(ds),2)
  assert -2<=D<=2 and max(0,D)-max(0,-D)==D
  for i in range(11):
   q=F(i,10);v=q*ds[0]+(1-q)*ds[1]
   assert min(ds)<=v<=max(ds)
   for k in (0,F(1,100),F(1,10)):
    u=D-k*3
    assert min(0,u)<=q*u<=max(0,u)
   n+=1
 m=0
 for den in range(1,21):
  for i in range(den+1):
   for j in range(den-i+1):
    p,q=F(i,den),F(j,den)
    v=4*(p+q)-4*(p-q)**2
    assert v>=0 and v==sum(w*(x-2*(p-q))**2 for w,x in ((p,2),(q,-2),(1-p-q,0)))
    for a,b in product((F(1,2),F(1),F(2)),repeat=2):
     mu=p*a-q*b
     assert mu==sum(w*x for w,x in ((p,a),(q,-b),(1-p-q,0)))
     assert p*a*a+q*b*b-mu*mu>=0
     m+=1
 print('terminal/mixture cases',n,'tail moment cases',m,'PASS')
if __name__=='__main__':main()
