from fractions import Fraction as F
import itertools,random,math
from paths106 import *
rng=random.Random(106);checks=0
for _ in range(5000):
    w=[rng.randrange(1,20) for _ in range(5)];v=[rng.randrange(1,20) for _ in range(5)];p=[F(x,sum(w)) for x in w];q=[F(x,sum(v)) for x in v]
    c=[F(rng.randrange(-30,31),100) for _ in w];u=[F(j)-z for j,z in zip(range(-2,3),c)]
    m=sum(x*y for x,y in zip(p,u));assert m==sum(x*j for x,j in zip(p,range(-2,3)))-sum(x*y for x,y in zip(p,c))
    tv=sum(abs(x-y) for x,y in zip(p,q))/2;assert abs(sum((x-y)*z for x,y,z in zip(p,q,u)))<=(max(u)-min(u))*tv
    var=sum(x*y*y for x,y in zip(p,u))-m*m;assert var>=0
    cov=sum((p[i]*(1-p[i]) if i==j else -p[i]*p[j])*u[i]*u[j] for i in range(5) for j in range(5))
    assert var==cov
    mu=float(m);ce=-math.log(sum(float(x)*math.exp(-float(y)) for x,y in zip(p,u)))
    assert ce<=mu+1e-12
    checks+=1
for a,b,c in itertools.product(range(-2,3),repeat=3):
    A=[a,b];B=A+[c];assert max(A)-a<=max(B)-a
    for chosen in B:assert chosen-a==(max(B)-a)-(max(B)-chosen)
    checks+=1
write(D/"THEORY_CHECK106.json",dict(exact_probability_and_covariance=5000,coverage_cases=125,total=checks,wolfram_hurdle_identity=0,scope="Independent arithmetic checks; same-context verification; general proof in THEORY106."))
