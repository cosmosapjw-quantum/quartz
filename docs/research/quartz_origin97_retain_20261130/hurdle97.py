"""Propensity-aware acquisition model for multiple reached Q64 prefix exposures."""
from paths97 import *
import live95 as old,weights97 as ww
import collections as C,statistics,math
PRICE=.002
def cell(x):return str(int(x[6]<.25 or x[4]>.30))
def fit(rows,exposures,prior):
 E=C.Counter()
 for x in exposures:E[(x['family'],x['cell'])]+=x['n']
 def stats(k):
  n=C.Counter()
  for (f,c),v in E.items():
   if k=='*' or c==k:n[f]+=v
  z=[r for r in rows if k=='*' or cell(r['features'])==k]
  w=[1/(n[r['family']]*r['prob']) for r in z]
  mass=sum(w);ch=sum(a for a,r in zip(w,z) if not r['same'])
  y=sum(a*(r['delta'][0]-PRICE*r['future_delta']) for a,r in zip(w,z) if not r['same'])
  c=sum(a*r['root_delta'] for a,r in zip(w,z));net=y-PRICE*c
  return dict(exposed=sum(n.values()),families=len(n),rows=len(z),changed=sum(not r['same'] for r in z),mass=mass,change_mass=ch,future_sum=y,root_sum=c,ht_net=net/max(1,len(n)))
 def est(a):
  # Weak empirical prior of one effective family; old96 first-prefix distribution not pooled as new samples.
  p=(prior['p_change']+a['change_mass'])/(1+a['mass'])
  g=(prior['mean_changed_net']+a['future_sum'])/(1+a['change_mass'])
  root=(prior['mean_root_calls']+a['root_sum'])/(1+a['mass'])
  return dict(p_change=p,mean_changed_net=g,mean_root_calls=root,gain=p*g-PRICE*root,raw=a)
 g=est(stats('*'));cc={}
 for k in ('0','1'):
  s=stats(k);cc[k]=est(s) if s['families']>=4 and s['mass']>=4 else dict(g,backoff=True)
 return dict(global_=g,cells=cc,price=PRICE,scope='multiple reached Q64 prefixes, known propensity weights with fixed exposure denominators, ratio estimates regularized by one prior pseudo-family; fixed Q96/B128 continuations; not IID')
def gate(m,pre):return m['cells'][cell(old.safe.x(pre))]['gain']>0.
def main():
 x=read(RUN/'RAPDEV97.json');assert sha(RUN/'RAPDEV97.json')==read(D/'INTAKE97.json')['rap']
 prev=read(P96/'HURDLE96.json')['model'];m=fit(x['rows'],x['exposures'],prev['global_'])
 z=dict(model=m,source=sha(Path(__file__)),data=sha(RUN/'RAPDEV97.json'),prior=sha(P96/'HURDLE96.json'),active=any(v['gain']>0 for v in m['cells'].values()),h96_static=all(v['gain']<=0 for v in prev['cells'].values()))
 assert z['h96_static'];dump(D/'HURDLE97.json',z)
 state=read(ww.P);eid='97:rapfi_targeted_pairs:'+read(D/'INTAKE97.json')['dev_lock'];assert eid not in state['origin97_updates']
 oldp=state['rapfi_local_pair_proposal'];mu=m['global_']['raw']['ht_net'];n=m['global_']['raw']['families']
 fac=math.exp(max(-1,min(1,mu*n/(n+8)/.05)))
 masses={'STOP64':oldp['masses']['STOP64']/fac,'BUY96':oldp['masses']['BUY96']*fac};t=sum(masses.values())
 state['rapfi_local_pair_proposal']=dict(evidence=eid,mean_purchase_net=mu,families=n,masses=masses,probabilities={k:v/t for k,v in masses.items()},prior=oldp,scope='HT fixed exposure family contrast, different population from old first-probe, proposal priority only')
 state['origin97_updates'].append(eid);ww.save(state)
 print('HURDLE97',z,'WEIGHT',state['rapfi_local_pair_proposal'],flush=True)
if __name__=='__main__':main()
