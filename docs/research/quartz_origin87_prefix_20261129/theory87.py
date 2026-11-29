from fractions import Fraction as F
from itertools import product
n=m=0
for a,b,c,d,e in product(range(-3,4),repeat=5):
 eps=F(abs(e),2);a,b,c,d=map(lambda x:F(x,2),(a,b,c,d))
 if max(abs(a-c),abs(b-d))>eps:continue
 regret=max(a,b)-(a if c>=d else b)
 assert regret<=2*eps
 if abs(c-d)>2*eps:assert regret==0
 for saved in range(5):
  if F(saved,10)>=2*eps:assert F(saved,10)-regret>=0
 n+=1
for a,b,c,d,e,f in product(range(-2,3),repeat=6):
 stop=[F(a),F(b)];cont=[F(c+d,2)-F(1,2),F(e+f,2)-F(1,2)]
 v=sum(max(x,y) for x,y in zip(stop,cont))/2
 assert v==max(sum(cont[i] if i in s else stop[i] for i in (0,1))/2 for s in ((),(0,),(1,),(0,1)))
 m+=1
assert max([0,1])-max([0])==1
print('uniform error and saving bound',n,'finite Bellman enumeration',m,'support gap counterexample PASS')
