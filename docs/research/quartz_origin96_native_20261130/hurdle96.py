"""Separate family-weighted posterior law for Rapfi incremental cap purchase.
Only executed paid prefix pairs. Unchanged actions have zero future gain."""
from paths96 import *
import live95,weights96
from data95 import lines
import collections as C,statistics,math,numpy as np
PRICE=.002
def context(x):return int(x[4]>.30)
def read_pairs():
 import paths95
 old=read(paths95.RUN/'RAPFI_DEV.json')
 assert sha(paths95.RUN/'RAPFI_DEV.json')==read(P95/'DATA_LOCK.json')['rapfi']
 l=read(D/'RAPDEV_LOCK.json');assert l['plan']==sha(D/'PLAN96.json') and l['source']==sha(D/'rapdata96.py')
 new=[];counts=C.Counter()
 for f in l['files']:
  p=RUN/f['file'];assert sha(p)==f['sha256']
  for ep in lines(p):
   counts['exposures']+=1;r=ep['pair']
   if r is None:counts['no_pair']+=1;continue
   assert r['delta'][1]==r['root_delta']+r['future_delta']
   if r['same']:assert r['delta'][0]==r['future_delta']==0
   new.append(dict(family=ep['job']['family'],features=r['features'],delta=r['delta'],root_delta=r['root_delta'],future_delta=r['future_delta'],same=r['same'],source='DEV96'))
 assert not {r['family'] for r in old}&{r['family'] for r in new}
 assert len(new)==sum(f['counts']['pairs'] for f in l['files'])
 return old,new,dict(counts)
def stat(rows):
 counts=C.Counter(r['family'] for r in rows);w=[1/counts[r['family']] for r in rows]
 n=sum(w);n1=sum(q for q,r in zip(w,rows) if not r['same'])
 future=sum(q*(r['delta'][0]-PRICE*r['future_delta']) for q,r in zip(w,rows) if not r['same'])
 root=sum(q*r['root_delta'] for q,r in zip(w,rows))
 return dict(n=n,change=n1,future_sum=future,root_sum=root,rows=len(rows),changed_rows=sum(not r['same'] for r in rows))
def estimate(a,global_):
 # Prior: one pseudo-family on event rate, two on conditional change gain
 # (zero mean), one on expected extra root calls (global empirical mean).
 n,c=a['n'],a['change'];p=(.5+c)/(1+n);g=a['future_sum']/(2+c)
 root=(a['root_sum']+global_['root_sum']/max(global_['n'],1))/(n+1)
 return dict(p_change=p,mean_changed_net=g,mean_root_calls=root,gain=p*g-PRICE*root,raw=a)
def fit(rows):
 global_=stat(rows);m=estimate(global_,global_);cells={}
 for k in (0,1):
  a=stat([r for r in rows if context(r['features'])==k])
  cells[str(k)]=estimate(a,global_) if a['n']>=4 else dict(m,backoff=True)
 return dict(global_=m,cells=cells,price=PRICE,threshold=.30,scope='family-weighted beta power likelihood and zero-mean conditional gain shrinkage, context backoff. Fixed Q96 continuation, not an IID move posterior')
def gate(m,pre):
 x=live95.safe.x(pre);return m['cells'][str(context(x))]['gain']>0.
def main():
 old,new,ct=read_pairs();m=fit(old+new)
 dump(D/'HURDLE96.json',dict(model=m,counts=dict(old=len(old),new=len(new),new_changed=sum(not r['same'] for r in new),**ct),lock=sha(D/'RAPDEV_LOCK.json'),old_lock=sha(P95/'DATA_LOCK.json')))
 # Separate newly measured local purchase contrast. Do not pool with NN tokens or whole-game policy utility.
 f=C.defaultdict(list)
 for r in new:f[r['family']].append(r['delta'][0]-PRICE*r['delta'][1])
 z=[statistics.mean(x) for x in f.values()];mu=statistics.mean(z);n=len(z)
 s=read(weights96.P);eid='96:rapfi_local_pair:'+sha(D/'RAPDEV_LOCK.json')
 assert eid not in s['origin96_updates'];s['origin96_updates'].append(eid)
 masses={'STOP64':math.exp(max(-1,min(1,-mu*n/(n+8)/.05))),'BUY96':math.exp(max(-1,min(1,mu*n/(n+8)/.05)))}
 t=sum(masses.values())
 s['rapfi_local_pair_proposal']=dict(evidence=eid,mean_purchase_net=mu,families=n,masses=masses,probabilities={k:v/t for k,v in masses.items()},scope='same prefix local pair contrast; separate from existing whole-game policy weights')
 weights96.save(s)
 print('NEW',len(new),'CHANGED',sum(not r['same'] for r in new),'HURDLE',m,'PAIR_WEIGHT',s['rapfi_local_pair_proposal'])
if __name__=='__main__':main()
