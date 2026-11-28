"""Independent census, exact weighted I-projection reference, ridge/covariance and heldout quadrature replay."""
from plan73 import D,T,P,ROOT,read,raw,sha,family
from audit73 import ATOMS,U,LAT,old,vec,predictions,signal,parameters,posterior,marginals,couple,kernel,summary,opts
from fractions import Fraction as F
from collections import Counter,defaultdict
import json,gzip,math,numpy as np
MODES=(('RES','single'),('RES','full'),('RES','diff'),('RES','common'),('RAW','full'))
POLS=('C0','SINGLE','PAIR','DIFF','COMMON','RAW','JOINT')
def close(x,y,tol=1e-10):
 if isinstance(x,dict):
  assert set(x)==set(y),(set(x),set(y))
  for k,v in x.items():close(v,y[k],tol)
 elif isinstance(x,(list,tuple)):
  assert len(x)==len(y)
  for a,b in zip(x,y):close(a,b,tol)
 elif isinstance(x,str) or x is None:assert x==y
 else:assert abs(x-y)<=tol*max(1.,abs(x),abs(y)),(x,y)
def weighted(rs):
 n=Counter((r['source'],r['domain']) for r in rs)
 return [(r,F(1,len(n)*n[r['source'],r['domain']])) for r in rs]
def main():
 pl=read(D/'PLAN.json');fit=read(T/'FIT.json');doc=read(D/'MODEL.json');lk=read(T/'DEV_LOCK.json')
 assert doc['O71']==read(P/'MODEL.json')['O71'] and doc['hist_data']==sha(P/'DATA.json.gz') and doc['dev_lock']==sha(T/'DEV_LOCK.json') and fit['model_sha256']==sha(D/'MODEL.json')
 with gzip.open(T/'DATA.json.gz','rt') as f:rows=json.load(f)
 byid={(r['source'],r['id']):r for r in rows};ex={tuple(a) for a in fit['excluded']};assert len(byid)==len(rows)
 ct=Counter();pres={};seen=set()
 for panel in ('MAIN','ARCHIVE','NOVEL','TRANSFER'):
  lock=read(P/(panel+'_LOCK.json'));assert sha(P/(panel+'_LOCK.json'))==pl['parent_lock_sha256'][panel]
  candidates={}
  for m in lock['files']:
   f=P/m['file'];assert sha(f)==m['sha256']
   for gs in raw(f):
    for arm in ('O71','J0'):
     g=gs[arm]
     for i,r in enumerate(g['rows']):
      p=r.get('resident72',{}).get('prefix',{})
      if not p.get('pair_ok'):continue
      x=r['allocation65'];a=x['chosen'];e={m:(n,w,pr) for m,n,w,pr in x['edges']};b={m:(l,u) for m,l,u in r['partial']['bounds']};s=[m for m in x['safe'] if b[m][0]!=b[m][1]]
      if a not in s or not e[a][0]:continue
      ff=[m for m in s if m!=a and e[m][0]];qq=[m for m in s if m!=a and not e[m][0]]
      if not ff or not qq:continue
      def key(m):n,w,pr=e[m];l,u=b[m];return (max(l,min(u,w/n)),n,pr,-m)
      ts={'5':max(ff,key=key),'6':max(qq,key=lambda m:(e[m][2],-m))}
      candidates.setdefault((g['seed'],tuple(r['history']),g['color']),(g['job']['id'],arm,i,ts,x,r['partial']['bounds']))
  js=[j for j in pl['roots'] if j['domain']==panel];assert len(js)==len(candidates)
  for j in js:assert candidates[(j['seed'],tuple(j['history']),j['color'])]==(j['family_id'],j['source_arm'],j['source_index'],j['targets'],j['snapshot'],j['bounds'])
  ct['census_roots']+=len(js)
 for m in lk['files']:
  f=T/m['file'];assert sha(f)==m['sha256']
  for z in raw(f):
   j=z['job'];i=j['id'];assert j==pl['roots'][i] and i not in seen;seen.add(i)
   ms=[j['incumbent'],j['targets']['5'],j['targets']['6']];ys=[[z['games'][rho][str(a)]['score2'] for a in ms] for rho in ('FREE','MA4')]
   dd=[sum(y[k]-y[0] for y in ys) for k in (1,2)];assert tuple(dd) in ATOMS
   ct['both_zero']+=dd==[0,0];ct['both_nonzero']+=all(dd);ct['opposed']+=dd[0]*dd[1]<0;ct['regime_reversal']+=sum((ys[0][k]-ys[0][0])*(ys[1][k]-ys[1][0])<0 for k in (1,2))
   nn=[[sum(r['actual_nn'] for r in z['games'][rho][str(a)]['rows'] if r['arm']=='Q') for a in ms] for rho in ('FREE','MA4')];obs={}
   for k,r in z['operations'].items():
    p=r['resident72']['prefix'];assert p['pair_ok'] and p['edges']==j['snapshot']['edges'] and p['incumbent']==ms[0]
    if i in pres:assert p==pres[i]
    else:pres[i]=p
    o=int(k)-2;v=[q[1] for q in r['allocation65']['steps'][4:]];q=predictions(p,o)
    obs[str(o)]=dict(raw=old.obs_bins(v,q,'RAW'),res=old.obs_bins(v,q,'RES'),v=v,pred=q,physical=r['actual_nn']-p['physical'],first_physical=r['allocation65']['steps'][4][4]-p['physical'])
    ct['requests']+=1;ct['diagnostic_physical']+=r['actual_nn'];ct['extra_physical']+=obs[str(o)]['physical']
   if ('NEW',i) in ex:continue
   row=byid['NEW',i];assert row['family_key']==list(family(j['source_opening'])) and row['board']==list(family(j['history'])) and row['split']==j['split']
   close(row['x'],vec(pres[i]));close(row['d'],dd);close(row['ys'],ys);close(row['nn'],nn);close(row['obs'],obs)
 assert len(seen)==ct['census_roots']==723 and ct['requests']==1446
 for k in ('diagnostic_physical','extra_physical'):assert ct[k]==lk['counts'][k]
 with gzip.open(P/'DATA.json.gz','rt') as f:hist=[r for r in json.load(f) if r['split']=='TRAIN']
 assert len(hist)==483
 for r in hist:
  k=('HIST',r['id'])
  if k in ex:continue
  close(dict(r,source='HIST'),byid[k])
 assert set(byid)|ex=={('NEW',i) for i in seen}|{('HIST',r['id']) for r in hist} and not set(byid)&ex
 tr=[r for r in rows if r['split']=='TRAIN'];hold=[r for r in rows if r['split']!='TRAIN']
 for k in ('family_key','board'):assert not {tuple(r[k]) for r in tr}&{tuple(r[k]) for r in hold}
 tw=weighted(tr);assert sum(w for r,w in tw)==1;n=len(tr);ref=[F(1,2)]*61
 for r,w in tw:ref[ATOMS.index(tuple(r['d']))]+=w*n
 close([float(p/(n+F(61,2))) for p in ref],doc['reference'])
 X=np.array([r['x'] for r,w in tw]);w=np.array([float(w) for r,w in tw]);center=np.array([math.fsum(float(w)*r['x'][i] for r,w in tw) for i in range(66)]);lat=LAT[[ATOMS.index(tuple(r['d'])) for r,_ in tw]]
 heads={}
 for kind in ('RAW','RES'):
  for op in (5,6):
   Y=np.array([signal(r['obs'][str(op)]['v'],r['obs'][str(op)]['pred'],kind,'full') for r,_ in tw])
   mu=np.sum(w[:,None]*Y,0);sd=np.maximum(np.sqrt(np.sum(w[:,None]*(Y-mu)**2,0)),1e-5);Z=Y/sd
   for variant in ('channels','null'):
    m=doc[variant][kind][str(op)];B=np.asarray(m['coef']);close(m['center'],center.tolist());close(m['scale'],sd.tolist())
    H=np.column_stack([np.ones(n),X-center,lat if variant=='channels' else np.zeros_like(lat)]);R=Z-H@B;g=H.T@(w[:,None]*R);g[1:]-=.02*B[1:]
    err=float(np.max(abs(g)));assert err<1e-10
    V=np.einsum('n,ni,nj->ij',w,R,R);S=.9*V+.1*np.diag(np.diag(V));l,O=np.linalg.eigh(S);S=(O*np.maximum(l,1e-6))@O.T;close(S.tolist(),m['cov'])
    heads[f'{kind}{op}:{variant}']=dict(gradient_max=err,min_eig=float(np.linalg.eigvalsh(S).min()))
 groups={}
 for sp in ('CAL','LOCALTEST'):
  rs=[r for r in rows if r['split']==sp];agg=defaultdict(Counter);cs=defaultdict(Counter);local=defaultdict(Counter);lc=defaultdict(Counter);cnt=Counter();maxerr=0;maxmean=0
  for r,wt in weighted(rs):
   w=float(wt);x=r['x'];y=ATOMS.index(tuple(r['d']));d=np.array([0,*[z/4 for z in r['d']]])
   a,b=marginals(x,doc);base=max(range(3),key=lambda i:([0,float(a@np.arange(-4,5)/4),float(b@np.arange(-4,5)/4)][i],i==0,-r['moves'][i]))
   p,info=couple(a,b,doc['reference']);cnt[info['status']]+=1
   if p is None:continue
   maxerr=max(maxerr,info['residual']);u=p@U;maxmean=max(maxmean,abs(u[1]-a@np.arange(-4,5)/4),abs(u[2]-b@np.arange(-4,5)/4));assert u.max()-u[base]<1e-10
   # For new raw roots also compare exact inherited action, not only the projected mean.
   z=old.decide(pres[r['id']],dict(O71=doc['O71']),'O71')['chosen'];assert r['moves'][base]==z
   agg['PRIOR']['nll']-=w*math.log(p[y]);agg['PRIOR']['brier']+=w*float(np.sum((p-np.eye(61)[y])**2));agg['PRIOR']['oracle_regret']+=w*(d.max()-d[base]);agg['PRIOR']['kl_reference']+=w*info['kl'];ss={};pp={}
   for op in (5,6):
    o=r['obs'][str(op)]
    for kind,mode in MODES:
     z=signal(o['v'],o['pred'],kind,mode);mu,S=parameters(doc['channels'][kind][str(op)],x,mode);pz,ln=posterior(p,z,mu,S);v=pz@U;i=max(range(3),key=lambda i:(v[i],i==0,-r['moves'][i]))
     _,lntrue=posterior(np.ones(1),z,mu[y:y+1],S);m0,S0=parameters(doc['null'][kind][str(op)],x,mode);_,ln0=posterior(np.ones(1),z,m0[y:y+1],S0)
     s=summary(p,kernel(doc,op,kind,mode,9),base);ss[op,kind,mode]=s;cost=o['first_physical'] if mode=='single' else o['physical'];pp[op,kind,mode]=(i,cost);k=kind+':'+mode;f=w/2;m=agg[k];c=cs[k]
     m['conditional_nll']-=f*lntrue;m['null_nll']-=f*ln0;m['observation_nll']-=f*ln;m['posterior_nll']-=f*math.log(max(float(pz[y]),1e-300));m['posterior_brier']+=f*float(np.sum((pz-np.eye(61)[y])**2))
     for k0 in ('evsi','mi','fish','smooth'):m[k0]+=f*s[k0]
     m['max_martingale']=max(m['max_martingale'],s['martingale']);m['always_net']+=f*(d[i]-d[base]-cost/500)
     c['pairs']+=1;c['changed']+=i!=base;c['help']+=d[i]>d[base];c['harm']+=d[i]<d[base];c['other_target']+=i!=base and i not in (0,op-4);c['above_price']+=s['evsi']>(1 if mode=='single' else 2)/500
   for pol in POLS:
    sc=[]
    for op,k,m in opts(pol):
     h=(op if op<7 else op-2,k,m);sc.append((ss[h]['evsi']-(1 if op<7 else 2)/500,op,h))
    net,op,k=max([(0.,0,None),*sc],key=lambda q:(q[0],-q[1]));i,cost=pp[k] if op else (base,0);c=lc[pol];c['roots']+=1;c['buy']+=op!=0;c['one']+=op in (5,6);c['two']+=op in (7,8);c['physical']+=cost;c['changed']+=i!=base;c['help']+=d[i]>d[base];c['harm']+=d[i]<d[base];m=local[pol]
    m['gain']+=w*d[i];m['root_net']+=w*(d[i]-cost/500);m['incremental']+=w*(d[i]-d[base]-cost/500)
    for j,rho in enumerate(('FREE','MA4')):m['gain_'+rho]+=w*(r['ys'][j][i]-r['ys'][j][0])/2;m['whole_net_'+rho]+=w*((r['ys'][j][i]-r['ys'][j][0])/2-(r['nn'][j][i]-r['nn'][j][0]+cost)/500)
  refg=fit['groups'][sp+':ALL']
  for k,m in agg.items():
   for key,z in m.items():close(z,refg['metrics'][k]['point'][key])
   if k!='PRIOR':close(dict(cs[k]),refg['metrics'][k]['counts'])
  for k,m in local.items():
   close(dict(m),refg['local'][k]['point'])
   close(dict(lc[k]),{a:b for a,b in refg['local'][k]['counts'].items() if a!='quad9_21_policy_disagree'})
  groups[sp]=dict(roots=len(rs),projection=dict(cnt),max_marginal_error=maxerr,max_mean_error=float(maxmean),metrics={k:dict(v) for k,v in agg.items()},local={k:dict(counts=dict(lc[k]),point=dict(v)) for k,v in local.items()})
 out=dict(counts=dict(ct),heads=heads,groups=groups,source=sha(T/'DATA.json.gz'),model=sha(D/'MODEL.json'))
 def scalar(x):
  if isinstance(x,np.generic):return x.item()
  raise TypeError(type(x))
 (T/'INDEPENDENT.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False,default=scalar)+'\n')
 print('INDEPENDENT',dict(ct),heads,{k:{z:v[z] for z in ('roots','projection','max_mean_error')} for k,v in groups.items()},flush=True)
if __name__=='__main__':main()
