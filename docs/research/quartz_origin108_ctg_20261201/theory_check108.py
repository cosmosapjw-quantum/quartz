from paths108 import *
from fractions import Fraction as F
import random,math
r=random.Random(108)
for i in range(4096):
 n=r.randrange(1,12);v=[F(r.randrange(-30,31),7) for _ in range(n)]+[F(0)]
 reward=[F(r.randrange(-20,21),5) for _ in range(n)]
 A=[reward[k]+v[k+1]-v[k] for k in range(n)]
 assert sum(A)==sum(reward)-v[0]
 z=[[F(r.randrange(-10,11),7) for _ in range(3)] for _ in range(n)]
 mass=[F(r.randrange(1,10)) for _ in z];p=[x/sum(mass) for x in mass];q=[F(1),F(-1,100),F(-1,100)]
 x=[sum(a*b for a,b in zip(q,a0)) for a0 in z]
 mu=[sum(p[k]*z[k][j] for k in range(n)) for j in range(3)]
 m=sum(a*b for a,b in zip(q,mu));assert m==sum(a*b for a,b in zip(p,x))
 cov=[[sum(p[k]*(z[k][a]-mu[a])*(z[k][b]-mu[b]) for k in range(n)) for b in range(3)] for a in range(3)]
 var=sum(q[a]*cov[a][b]*q[b] for a in range(3) for b in range(3))
 assert var==sum(a*(b-m)**2 for a,b in zip(p,x))>=0
 bins=[r.randrange(3) for _ in x];cells={c:sum(p[k]*x[k] for k in range(n) if bins[k]==c) for c in set(bins)}
 assert sum(cells.values())==m and sum(max(0,c) for c in cells.values())>=max(m,0)
assert -F(1,100)*(-4+10)==-F(6,100)
write(D/"THEORY_CHECK108.json",dict(exact_cases=4096,identities=["finite telescoping","joint covariance","partition Jensen"],local_tail_counterexample="-0.06",wolfram_telescoping=0,scope="Exact finite arithmetic checks, not population claims."))
