"""Independent reference for finite endpoint predictive model and exact prefix certificate."""
from fractions import Fraction as F
from itertools import product
from functools import lru_cache
def mean(s,n):return s/n if n else s*0
def step(s,n,x):return s+x,n+1
def model(s,n):
    m=mean(s,n);return ((-1,(1-m)/2),(1,(1+m)/2))
def bellman(stats,used,h,c):
    """Endpoint surrogate, pseudo-count strictly positive; ties stop, then arm 0."""
    q=[mean(*v) for v in stats];best=max(q);arm=None
    if h:
        for i in range(2):
            if used[i]>=2:continue
            val=-c
            for x,p in model(*stats[i]):
                t=list(stats);t[i]=step(*t[i],x);k=list(used);k[i]+=1
                val+=p*bellman(tuple(t),tuple(k),h-1,c)[0]
            if val>best:
                best,arm=val,i
    return best,arm
def exact_ints(old,now,used,d):
    out=[]
    for (n,w),(_,s),k in zip(old,now,used):
        lo=hi=s
        for _ in range(2-k):lo-=1;hi+=1
        def f(x):return (d*w+x-w)/(d*n+2)
        out.append((f(lo),f(hi)))
    return out
def cert(ints):
    (lb,ub),(lr,ur)=ints
    return 0 if lb>=ur else 1 if lr>ub else None
def check():
    c=F(1,100);N=0;strict=0;witness=None
    for n,k in product(range(1,6),repeat=2):
      for a in range(-n,n+1):
       for b in range(-k,k+1):
        st=((F(a),F(n)),(F(b),F(k)))
        q=max(mean(*s) for s in st)
        one,i=bellman(st,(0,0),1,c);two,j=bellman(st,(0,0),2,c)
        assert two>=one>=q
        if i is None and j is not None:
            strict+=1
            if witness is None:witness=dict(stats=[[str(x) for x in s] for s in st],stop=str(q),one=str(one),two=str(two),arm=j)
        for s in st:
            assert sum(p*mean(*step(*s,x)) for x,p in model(*s))==mean(*s)
        N+=1
    checked=certified=0
    for n,k in product(range(3),repeat=2):
      for a in range(-n,n+1):
       for b in range(-k,k+1):
        old=((n,F(a)),(k,F(b)))
        for d in (F(0),F(1,2),F(1)):
         for seq in product((-1,0,1),repeat=4):
          now=[list(x) for x in old];used=[0,0]
          for t in range(5):
            ci=cert(exact_ints(old,now,used,d))
            full=[(d*a+seq[0]+seq[2])/(d*n+2),(d*b+seq[1]+seq[3])/(d*k+2)]
            if ci is not None:assert ci==int(full[1]>full[0]);certified+=1
            checked+=1
            if t<4:
                i=t%2;used[i]+=1;now[i][0]+=1;now[i][1]+=seq[t]
    return dict(bellman_cases=N,strict_nonmyopic_cases=strict,witness=witness,prefix_checks=checked,certified=certified)
if __name__=="__main__":
 import json
 print(json.dumps(check(),sort_keys=True))
