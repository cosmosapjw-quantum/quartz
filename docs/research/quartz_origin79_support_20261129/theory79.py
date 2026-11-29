from fractions import Fraction as F
from itertools import product
def main():
 ncases=0
 for K in range(1,50):
  n=[0]*K
  for N in range(1,1537):
   i=min(range(K),key=lambda i:(n[i],i));n[i]+=1
   assert max(n)-min(n)<=1 and min(n)==N//K and sum(n)==N
   ncases+=1
 cases=0
 for n in range(1,20):
  for m in range(n+1):
   for p,mu,k in product([F(0),F(1,3),F(1)],[F(-1),F(0),F(1)],(1,2,8)):
    S=m*mu
    prob=F(m+k*p,n+k)
    cond=(S+k*p*mu)/(m+k*p) if m+k*p else F(0)
    assert prob*cond==(S+k*p*mu)/(n+k)
    assert F(m,n)*mu==S/n
    cases+=1
 print('coverage cases',ncases,'coherent/hurdle cases',cases,'PASS')
if __name__=='__main__':main()
