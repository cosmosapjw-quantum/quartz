"""Post-fit diagnostic: observation tails and deterministic arena quadrature subset.
No refit, tuning, or new game; first eligible root per seed/arm/panel in lock order."""
from plan73 import D,T,read,raw,sha
from audit73 import ATOMS,marginals,couple,signal,parameters,posterior,decide
import numpy as np, math,json,gzip
from collections import Counter
def main():
 doc=read(D/'MODEL.json');fit=read(D/'FIT.json')
 with gzip.open(D/'DATA.json.gz','rt') as f:rows=json.load(f)
 tail={}
 for sp in ('CAL','LOCALTEST'):
  rs=[r for r in rows if r['split']==sp];n=Counter(r['domain'] for r in rs)
  for kind in ('RAW','RES'):
   for op in (5,6):
    cases=[];wtotal=0
    for r in rs:
     w=1/(len(n)*n[r['domain']]);p,info=couple(*marginals(r['x'],doc),doc['reference']);assert p is not None
     y=ATOMS.index(tuple(r['d']));o=r['obs'][str(op)];z=signal(o['v'],o['pred'],kind,'full');mu,S=parameters(doc['channels'][kind][str(op)],r['x'],'full')
     _,l=posterior(np.ones(1),z,mu[y:y+1],S);pz,_=posterior(p,z,mu,S);dx=z-mu[y];m2=float(dx@np.linalg.solve(S,dx))
     cases.append(dict(id=r['id'],domain=r['domain'],d=r['d'],signal=z.tolist(),mean=mu[y].tolist(),sd=np.sqrt(np.diag(S)).tolist(),mahalanobis2=m2,nll=-l,weighted_nll=-l*w,posterior_nll=-math.log(max(float(pz[y]),1e-300)),underflow=bool(pz[y]==0),weight=w))
     wtotal+=w
    assert abs(wtotal-1)<1e-10
    cases.sort(key=lambda c:c['weighted_nll'],reverse=True);mean=math.fsum(c['weighted_nll'] for c in cases)
    tail[f'{sp}:{kind}:{op}']=dict(n=len(cases),conditional_nll=mean,mahalanobis2_max=max(c['mahalanobis2'] for c in cases),mahalanobis2_gt25=sum(c['mahalanobis2']>25 for c in cases),posterior_underflow=sum(c['underflow'] for c in cases),top3_weighted_contribution=math.fsum(c['weighted_nll'] for c in cases[:3]),top3=cases[:3])
   expected=fit['groups'][sp+':ALL']['metrics'][kind+':full']['point']['conditional_nll'];assert abs(sum(tail[f'{sp}:{kind}:{op}']['conditional_nll'] for op in (5,6))/2-expected)<1e-8*max(1,abs(expected))
 arena={}
 for panel in ('MAIN','ARCHIVE','NOVEL','TRANSFER'):
  lock=read(T/(panel+'_LOCK.json'));seen=set();out=[]
  for f in lock['files']:
   path=T/f['file'];assert sha(path)==f['sha256']
   for gs in raw(path):
    for pol in ('SINGLE','PAIR','DIFF','COMMON','RAW','JOINT'):
     g=gs[pol];key=(g['seed'],pol)
     if key in seen:continue
     for r in g['rows']:
      p=r.get('resident72',{}).get('prefix',{})
      if not p.get('pair_ok'):continue
      ds=[decide(p,doc,pol,n) for n in (9,15,21)]
      rec=r['gvoc73']['decision'];assert ds[0]['op']==rec['op']
      out.append(dict(seed=g['seed'],policy=pol,history=r['history'],ops=[d['op'] for d in ds],max_net_9_21=max(abs(ds[0]['net'][k]-ds[2]['net'][k]) for k in ds[0]['net']),max_net_15_21=max(abs(ds[1]['net'][k]-ds[2]['net'][k]) for k in ds[0]['net'])))
      seen.add(key);break
  arena[panel]=dict(n=len(out),disagree_9_21=sum(z['ops'][0]!=z['ops'][2] for z in out),disagree_15_21=sum(z['ops'][1]!=z['ops'][2] for z in out),max_net_9_21=max(z['max_net_9_21'] for z in out),max_net_15_21=max(z['max_net_15_21'] for z in out),rows=out)
 result=dict(scope='post-fit, frozen model, no tuning; first eligible root per seed/arm/panel in lock order',model_sha256=sha(D/'MODEL.json'),tail=tail,arena=arena)
 (T/'DIAGNOSTIC.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
 for k,v in tail.items():print(k,{q:x for q,x in v.items() if q!='top3'},'worst',v['top3'][0])
 for k,v in arena.items():print(k,{q:x for q,x in v.items() if q!='rows'})
if __name__=='__main__':main()
