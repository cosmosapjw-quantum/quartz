"""Root-only program adapter and empirical conservative VOC selector."""
import math,bisect
def robust_gain(v,base):
 assert len(v)==len(base)==2
 return min(a-b for a,b in zip(v,base))
def cell(ranks):
 return 2*int(ranks['JSD']>=.5)+int(ranks['SUSC']>=.5)
def select(table,price):
 if price is None:return 'C0'
 # rounded comparison only for mathematical ties, not a fitted tolerance
 return min(table,key=lambda a:(-round(table[a][0]-price*table[a][1],12),a!='C0',table[a][1],a))
def fit(rows,arms,k):
 assert rows and k>0
 def means(xs,a,prior=None):
  if prior is None:return [sum(r['arms'][a][f] for r in xs)/len(xs) for f in ('gain','extra')]
  return [(sum(r['arms'][a][f] for r in xs)+k*prior[i])/(len(xs)+k) for i,f in enumerate(('gain','extra'))]
 g={a:means(rows,a) for a in arms};bins=[{a:means([r for r in rows if r['bin']==j],a,g[a]) for a in arms} for j in range(4)]
 return g,bins
def program(base,cfg,joint,price=.5):
 z=dict(base);r=z['ranks'];g=cfg['genes'];f=[x for x in g if x in r] or ['GAP']
 d=sum(r[x] for x in f)/len(f)
 if cfg['mode']=='ADD':
  v=(r['JSD']+r['SUSC'])/2;rr=joint['ADD'];d=(bisect.bisect_left(rr,v)+bisect.bisect_right(rr,v))/(2*len(rr));z['context_score']=v
 elif cfg['mode']!='ORIGINAL':raise ValueError(cfg['mode'])
 n=max(4,min(16,round(cfg['target']+8*(d-price)))) if cfg['adaptive'] else cfg['target']
 z.update(visits=n,genes=g,difficulty=d,price=price,context_mode=cfg['mode'])
 return z
def decide(pre,doc,ref,joint,arms,which,model=None):
 import budget76 as b
 base=b.choose(pre,doc,ref,b.config([],4,False),.5)
 name=which
 if which in ('VOC_GLOBAL','VOC_CONTEXT'):
  assert model is not None
  name=model[which]['mapping'][cell(base['ranks'])]
 z=program(base,arms[name],joint);z['program78']=name
 return z
