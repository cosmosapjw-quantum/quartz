from fractions import Fraction as F
from itertools import product
import json
n=0
# Three own-turn finite binary tree: arbitrary baseline/candidate policies and node rewards.
# Leaf payoff in {-1,0,1}, per-action integer cost. Exhaust fixed reward vectors, paths.
for y in product((-1,0,1),repeat=4):
 for b in product((0,1),repeat=3):
  V=[None]*3
  for i in (1,2):V[i]=F(y[2*(i-1)+b[i]])-F(b[i],100)
  V[0]=V[1+b[0]]-F(b[0],100)
  for p in product((0,1),repeat=3):
   i=1+p[0];ret=F(y[2*(i-1)+p[i]])-F(p[0]+p[i],100)
   adv0=V[i]-F(p[0],100)-V[0]
   adv1=F(y[2*(i-1)+p[i]])-F(p[i],100)-V[i]
   assert ret-V[0]==adv0+adv1;n+=1
m=0
for p in (F(1,4),F(1,2),F(3,4),F(1)):
 for u in map(F,range(-5,6)):
  assert p*u/p+(1-p)*0==u;m+=1
print(json.dumps(dict(telescope_cases=n,propensity_cases=m,scope='exact finite deterministic toy trees, not MCTS empirical performance')))
