from theory77 import form
from plan77 import P
import bisect,sys
sys.path.insert(0,str(P))
import budget76 as b
def midrank(ref,v):
 assert ref
 return (bisect.bisect_left(ref,v)+bisect.bisect_right(ref,v))/(2*len(ref))
def cap(d,lam):return max(4,min(16,round(8+8*(d-lam))))
def choose(pre,doc,ref,joint,arm,lam):
 cfg=b.config(arm['genes'],8,arm['adaptive']);z=b.choose(pre,doc,ref,cfg,lam)
 m=arm['mode']
 if m!='ORIGINAL':
  assert arm['adaptive'];r=z['ranks'];v=form(m,r['JSD'],r['SUSC']);d=midrank(joint[m],v)
  z.update(visits=cap(d,lam),difficulty=d,context_score=v)
 z['context_mode']=m
 return z
