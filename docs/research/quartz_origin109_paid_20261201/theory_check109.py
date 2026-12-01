from fractions import Fraction as F
from itertools import product
from paid109 import *
def exact():
    cases=certs=0
    for n,k in product(range(5),repeat=2):
      for w in range(-n,n+1):
       for v in range(-k,k+1):
        for d in (F(0),F(1,2),F(1)):
         lb,ub=(d*w-2)/(d*n+2),(d*w+2)/(d*n+2)
         lr,ur=(d*v-2)/(d*k+2),(d*v+2)/(d*k+2)
         c=0 if lb>=ur else 1 if lr>ub else None
         for a,b in product(range(-2,3),repeat=2):
          u=(d*w+a)/(d*n+2);x=(d*v+b)/(d*k+2)
          assert lb<=u<=ub and lr<=x<=ur
          if c is not None:assert c==int(x>u);certs+=1
          cases+=1
    # For finite context, oracle adaptation weakly dominates both fixed choices.
    dominance=0
    for xs in product(range(-3,4),repeat=4):
      assert sum(max(0,x) for x in xs)>=max(0,sum(xs))
      assert sum(max(0,x) for x in xs)-max(0,sum(xs))==min(sum(max(0,x) for x in xs),sum(max(0,-x) for x in xs))
      dominance+=1
    return dict(exact_completions=cases,certified_completions=certs,dominance_cases=dominance)
if __name__=="__main__":
    import json
    print(json.dumps(exact(),sort_keys=True))
