"""Frozen post-fit typed-observation and predictive-tail checks, no model changes."""
from plan74 import D,T,P,ROOT,read,raw,sha,family
from audit74 import old,ATOMS,U,params,posterior,kernel,summary,kindof,opts,logpdf
from collections import Counter,defaultdict
from statistics import NormalDist
import json,gzip,math,numpy as np
def scalar(x):
 if isinstance(x,np.generic):return x.item()
 raise TypeError(type(x))
def main():
 doc=read(D/'MODEL.json');pl=read(D/'PLAN.json');f=read(D/'FIT.json');assert sha(D/'MODEL.json')==f['model_sha256']
 with gzip.open(D/'DATA.json.gz','rt') as z:rows=json.load(z)
 byid={(r['source'],r['id']):r for r in rows};hist=read(P/'PLAN.json')
 with gzip.open(P/'DATA.json.gz','rt') as z:oldrows=json.load(z)
 r=next(r for r in oldrows if r['source']=='NEW' and r['id']==626);assert r['split']=='LOCALTEST' and r['d']==[0,0]
 assert not any(z['split']=='TRAIN' and (z['board']==r['board'] or z['family_key']==r['family_key']) for z in rows)
 source=None
 for v in read(P/'DEV_LOCK.json')['files']:
  p=P/v['file'];assert sha(p)==v['sha256']
  for z in raw(p):
   if z['job']['id']==626:source=z;break
  if source:break
 assert source and source['job']==hist['roots'][626]
 a,b=old.marginals(r['x'],doc['O73']);p,inf=old.couple(a,b,doc['O73']['reference']);y=ATOMS.index((0,0));ms=r['moves'];b0=max(range(3),key=lambda i:((p@U)[i],i==0,-ms[i]));stress={}
 for op in (5,6):
  receipt=source['operations'][str(op+2)];o=r['obs'][str(op)];z=old.signal(o['v'],o['pred'],'RES','full')
  t=dict(history=source['job']['history'],seed=source['job']['seed'],moves=ms,steps=receipt['allocation65']['steps'][4:],true_score=r['ys'],observation=z.tolist(),prior_true=float(p[y]),prior_mean=(p@U).tolist(),prior_choice=ms[b0],models={})
  m=doc['channels'][str(op)];mu,S,H,base=params(m,r['x'],'full')
  for k in ('O73','GAUSS','STUDENT','MIX'):
   if k=='O73':
    M,V=old.parameters(doc['O73']['channels']['RES'][str(op)],r['x'],'full');q,ln=old.posterior(p,z,M,V);rho=1.
   else:q,ln,rho=posterior(p,z,mu,S,H,m['epsilon'],k,base)
   v=q@U;i=max(range(3),key=lambda i:(v[i],i==0,-ms[i]));kl=math.fsum(float(a)*math.log(float(a/b)) for a,b in zip(q,p) if a>0)
   t['models'][k]=dict(true_posterior=float(q[y]),posterior_nll=-math.log(max(float(q[y]),1e-300)),predictive_nll=-ln,posterior_mean=v.tolist(),posterior_choice=ms[i],rho=rho,kl=kl)
  stress[str(op)]=t
 # Typed source receipts: raw terminal bit, not label-defined outlier.
 typed={}
 for cohort,folder,ids in [('NEW',D,{j['id']:j['split'] for j in pl['roots']}),('H73_NEW',P,{r['id']:'TRAIN' for r in oldrows if r['source']=='NEW' and r['split']=='TRAIN'})]:
  c=Counter();ex=[]
  for v in read(folder/'DEV_LOCK.json')['files']:
   path=folder/v['file'];assert sha(path)==v['sha256']
   for z in raw(path):
    j=z['job'];i=j['id']
    if i not in ids:continue
    for k,o in z['operations'].items():
     for idx,step in enumerate(o['allocation65']['steps'][4:]):
      key=ids[i]+':'+k+':'+str(idx);c[key+':visits']+=1;c[key+':terminal']+=step[2]
      if step[2]:ex.append(dict(id=i,split=ids[i],op=k,step=step))
  typed[cohort]=dict(counts=dict(c),terminal_cases=ex)
 # Include original historical source O72 TRAIN as a separate typed census.
 h72=P.parent/'quartz_origin72_differential_20261129';ids={r['id'] for r in oldrows if r['source']=='HIST' and r['split']=='TRAIN'};c=Counter();ex=[]
 for v in read(h72/'DEV_LOCK.json')['files']:
  path=h72/v['file'];assert sha(path)==v['sha256']
  for z in raw(path):
   i=z['job']['id']
   if i not in ids:continue
   for k,o in z['operations'].items():
    for idx,step in enumerate(o['allocation65']['steps'][4:]):
     key='TRAIN:'+k+':'+str(idx);c[key+':visits']+=1;c[key+':terminal']+=step[2]
     if step[2]:ex.append(dict(id=i,op=k,step=step))
 typed['H73_HIST']=dict(counts=dict(c),terminal_cases=ex)
 # Marginal conditional PIT coverage: actual observations conditional on recorded true class.
 def cdf(z,mu,s,kind):
  t=(z-mu)/s
  if kind=='GAUSS':return NormalDist().cdf(float(t))
  u=t/math.sqrt(4+t*t);return .5+.75*u-.25*u**3
 coverage={};reliability={}
 for sp in ('CAL','LOCALTEST'):
  rs=[r for r in rows if r['split']==sp];N=Counter(r['domain'] for r in rs);cc=defaultdict(Counter);rel=defaultdict(Counter)
  for r in rs:
   w=1/(len(N)*N[r['domain']]);a,b=old.marginals(r['x'],doc['O73']);p,_=old.couple(a,b,doc['O73']['reference']);y=ATOMS.index(tuple(r['d']))
   for op in (5,6):
    o=r['obs'][str(op)];z=old.signal(o['v'],o['pred'],'RES','full');m=doc['channels'][str(op)];mu,S,H,base=params(m,r['x'],'full');e=m['epsilon']
    for k in ('GAUSS','STUDENT','MIX'):
     q,ln,rho=posterior(p,z,mu,S,H,e,k,base)
     for j,mode in enumerate(('common','diff')):
      a=cdf(z[j],mu[y,j],math.sqrt(S[j,j]),'GAUSS' if k=='MIX' else k)
      if k=='MIX':a=(1-e)*a+e*cdf(z[j],base[j],math.sqrt(H[j,j]),'STUDENT')
      c=cc[k+':'+str(op)+':'+mode];c['n']+=1;c['weight']+=w
      for level in (.9,.95,.99):
       c[f'coverage_{level}']+=w*((1-level)/2<=a<=(1+level)/2)
     if k=='MIX':
      label=str(op)+':'+('LOW' if rho<=.5 else 'HIGH');c=rel[label];c['n']+=1;c['weight']+=w;c['rho_sum']+=w*rho;c['prior_nll_sum']-=w*math.log(p[y]);c['posterior_nll_sum']-=w*math.log(max(float(q[y]),1e-300));c['both_zero']+=r['d']==[0,0]
  coverage[sp]={k:dict(v) for k,v in cc.items()};reliability[sp]={k:dict(v) for k,v in rel.items()}
 # Deterministic fixed arena subset from first eligible root in each seed and policy. Reuse low-order recorded nets.
 samples=[]
 for panel in ('MAIN','ARCHIVE','NOVEL','TRANSFER'):
  lock=read(T/(panel+'_LOCK.json'));seen=set()
  for f0 in lock['files']:
   path=T/f0['file'];assert sha(path)==f0['sha256']
   for gs in raw(path):
    for pol in ('GAUSS','STUDENT','MIX','MIX1','MIXPAIR','ABSTAIN'):
     g=gs[pol];key=(g['seed'],pol)
     if key in seen:continue
     for r in g['rows']:
      pre=r.get('resident72',{}).get('prefix',{})
      if not pre.get('pair_ok'):continue
      q=r['gvoc74']['decision'];assert not q['fallback']
      ms=[pre['incumbent'],dict(pre['targets'])[5],dict(pre['targets'])[6]]
      samples.append(dict(panel=panel,seed=g['seed'],pol=pol,history=r['history'],prior=q['prior'],base=ms.index(q['chosen']),op12=q['op'],net12=q['net'],net20={},net32={}))
      seen.add(key);break
 for k in ('GAUSS','STUDENT','MIX'):
  for op in (5,6,7,8):
   b=op if op<7 else op-2;mode='single' if op<7 else 'full'
   for n in (20,32):
    sub=[r for r in samples if kindof(r['pol'])==k and op in opts(r['pol'])]
    if not sub:continue
    K=kernel(doc,b,mode,k,n)
    for r in sub:
     z=summary(r['prior'],K,r['base'],r['pol']=='ABSTAIN');r['net'+str(n)][str(op)]=z['evsi']-(1 if op<7 else 2)/500
    import audit74;audit74._CACHE.pop((id(doc),b,mode,k,n));del K
 ag=defaultdict(Counter)
 for r in samples:
  for n in (12,20,32):r['op'+str(n)+'_replay']=max([0,*opts(r['pol'])],key=lambda o:(r['net'+str(n)].get(str(o),0.),-o))
  assert r['op12_replay']==r['op12']
  c=ag[r['panel']];c['n']+=1;c['disagree12_32']+=r['op12']!=r['op32_replay'];c['disagree20_32']+=r['op20_replay']!=r['op32_replay'];c['max_net12_32']=max(c['max_net12_32'],max(abs(r['net12'][o]-r['net32'][o]) for o in r['net12']))
  c['max_net20_32']=max(c['max_net20_32'],max(abs(r['net20'][o]-r['net32'][o]) for o in r['net20']))
  del r['prior']
 out=dict(scope='post-fit diagnostics, no tuning; old root626 excluded from fit; observed terminal bits; marginal PIT conditional on true latent labels; reliability latent not ground truth; first eligible arena per seed/policy/panel',model_sha256=sha(D/'MODEL.json'),stress626=stress,typed=typed,coverage=coverage,reliability=reliability,arena={k:dict(v) for k,v in ag.items()},arena_rows=samples)
 (T/'DIAGNOSTIC.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False,default=scalar)+'\n')
 print('stress626',stress,flush=True);print('typed',typed,flush=True);print('coverage',coverage,flush=True);print('reliability',reliability,flush=True);print('arena',dict(ag),flush=True)
if __name__=='__main__':main()
