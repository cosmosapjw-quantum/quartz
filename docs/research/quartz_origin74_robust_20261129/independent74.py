"""Independent census, exact weighted I-projection reference, ridge/covariance and heldout quadrature replay."""
from plan74 import D,T,P,ROOT,read,raw,sha,family
from audit74 import ATOMS,U,LAT,old,vec,predictions,logpdf,posterior,params,kernel,summary,opts,kindof
from fractions import Fraction as F
from collections import Counter,defaultdict
import json,gzip,math,numpy as np
MODES=(('RES','single'),('RES','full'),('RES','diff'),('RES','common'),('RAW','full'))
POLS=('C0','O73','GAUSS','STUDENT','MIX','MIX1','MIXPAIR','ABSTAIN')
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
 assert doc['O73']==read(P/'MODEL.json') and doc['hist_data']==sha(P/'DATA.json.gz') and doc['dev_lock']==sha(T/'DEV_LOCK.json') and fit['model_sha256']==sha(D/'MODEL.json')
 with gzip.open(T/'DATA.json.gz','rt') as f:rows=json.load(f)
 byid={(r['source'],r['id']):r for r in rows};ex={tuple(a) for a in fit['excluded']};assert len(byid)==len(rows)
 ct=Counter();pres={};seen=set()
 for panel in ('MAIN','ARCHIVE','NOVEL','TRANSFER'):
  lock=read(P/(panel+'_LOCK.json'));assert sha(P/(panel+'_LOCK.json'))==pl['parent_lock_sha256'][panel]
  candidates={}
  for m in lock['files']:
   f=P/m['file'];assert sha(f)==m['sha256']
   for gs in raw(f):
    for arm in ('C0',):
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
    obs[str(o)]=dict(raw=old.old.obs_bins(v,q,'RAW'),res=old.old.obs_bins(v,q,'RES'),v=v,pred=q,physical=r['actual_nn']-p['physical'],first_physical=r['allocation65']['steps'][4][4]-p['physical'])
    ct['requests']+=1;ct['diagnostic_physical']+=r['actual_nn'];ct['extra_physical']+=obs[str(o)]['physical']
   if ('NEW',i) in ex:continue
   row=byid['NEW',i];assert row['family_key']==list(family(j['source_opening'])) and row['board']==list(family(j['history'])) and row['split']==j['split']
   close(row['x'],vec(pres[i]));close(row['d'],dd);close(row['ys'],ys);close(row['nn'],nn);close(row['obs'],obs)
 assert len(seen)==ct['census_roots']==418 and ct['requests']==836
 for k in ('diagnostic_physical','extra_physical'):assert ct[k]==lk['counts'][k]
 with gzip.open(P/'DATA.json.gz','rt') as f:hist=[r for r in json.load(f) if r['split']=='TRAIN']
 assert len(hist)==891
 for r in hist:
  k=('H73_'+r['source'],r['id'])
  if k in ex:continue
  close(dict(r,source=k[0]),byid[k])
 assert set(byid)|ex=={('NEW',i) for i in seen}|{('H73_'+r['source'],r['id']) for r in hist} and not set(byid)&ex
 tr=[r for r in rows if r['split']=='TRAIN'];hold=[r for r in rows if r['split']!='TRAIN']
 for k in ('family_key','board'):assert not {tuple(r[k]) for r in tr}&{tuple(r[k]) for r in hold}
 tw=weighted(tr);assert sum(w for r,w in tw)==1;n=len(tr)
 X=np.array([r['x'] for r,w in tw]);w=np.array([float(w) for r,w in tw]);center=np.array([math.fsum(float(w)*r['x'][i] for r,w in tw) for i in range(66)]);lat=LAT[[ATOMS.index(tuple(r['d'])) for r,_ in tw]];heads={}
 for op in (5,6):
  Z=np.array([old.signal(r['obs'][str(op)]['v'],r['obs'][str(op)]['pred'],'RES','full') for r,_ in tw]);mu=np.sum(w[:,None]*Z,0);sd=np.maximum(np.sqrt(np.sum(w[:,None]*(Z-mu)**2,0)),1e-5);Y=Z/sd
  for kind in ('channels','null'):
   m=doc[kind][str(op)];B=np.asarray(m['coef']);close(m['center'],center.tolist());close(m['scale'],sd.tolist());H0=np.column_stack([np.ones(n),X-center]);H=np.column_stack([H0,lat if kind=='channels' else np.zeros_like(lat)]);R=Y-H@B;g=H.T@(w[:,None]*R);g[1:]-=.02*B[1:]
   err=float(np.max(abs(g)));assert err<1e-10
   V=np.einsum('n,ni,nj->ij',w,R,R);S=.9*V+.1*np.diag(np.diag(V));l,O=np.linalg.eigh(S);S=(O*np.maximum(l,1e-6))@O.T;close(S.tolist(),m['cov']);S=np.diag(sd)@S@np.diag(sd)
   BG=np.diag(np.maximum(.25,4*np.sqrt(np.diag(S)))**2);close(BG.tolist(),m['background'])
   base=(H0@B[:67])*sd;loc=(H@B)*sd;lg=logpdf(Z,loc,S,'GAUSS');lh=logpdf(Z,base,BG,'STUDENT');e=m['epsilon']
   resp=np.exp(lh+math.log(e)-np.logaddexp(lg+math.log1p(-e),lh+math.log(e)))
   score=math.fsum(float(v)*(float(r)-e)/(e*(1-e)) for v,r in zip(w,resp))+.5/n*(1/e-1/(1-e));assert abs(score)<1e-8
   close(e,fit['fit'][str(op)][kind]['epsilon']);heads[f'{op}:{kind}']=dict(gradient_max=err,epsilon_score=score,epsilon=e)
 groups={};num=0;max_mix_id=0.;max_kl=0.;max_inv=0.
 for sp in ('CAL','LOCALTEST'):
  rs=[r for r in rows if r['split']==sp];agg=defaultdict(Counter);cs=defaultdict(Counter);lc=defaultdict(Counter);lv=defaultdict(Counter)
  for r,wt in weighted(rs):
   w=float(wt);x=r['x'];y=ATOMS.index(tuple(r['d']));d=[0,*r['d']]
   a,b=old.marginals(x,doc['O73']);uu=[0,float(a@np.arange(-4,5)/4),float(b@np.arange(-4,5)/4)];base=max(range(3),key=lambda i:(uu[i],i==0,-r['moves'][i]));p,info=old.couple(a,b,doc['O73']['reference']);assert p is not None and (p@U).max()-(p@U)[base]<1e-10
   # Check frozen exact O71 no-buy action by inherited independent implementation.
   z=old.decide(pres[r['id']],doc['O73'],'C0')['chosen'];assert r['moves'][base]==z
   ss={};pp={};rr={};costs={}
   agg['PRIOR']['nll']-=w*math.log(p[y]);agg['PRIOR']['brier']+=w*float(np.sum((p-np.eye(61)[y])**2));agg['PRIOR']['oracle_regret']+=w*(max(d)-d[base])/4
   for op in (5,6,7,8):
    b=op if op<7 else op-2;mode='single' if op<7 else 'full';o=r['obs'][str(b)];z=old.signal(o['v'],o['pred'],'RES',mode);cost=costs[op]=o['first_physical'] if op<7 else o['physical'];m=doc['channels'][str(b)];m0=doc['null'][str(b)]
    mu,S,H,x0=params(m,x,mode);mu0,S0,H0,x00=params(m0,x,mode);pg=None
    for kind in ('GAUSS','STUDENT','MIX','O73'):
     if kind=='O73':
      q0,V=old.parameters(doc['O73']['channels']['RES'][str(b)],x,mode);q1,V1=old.parameters(doc['O73']['null']['RES'][str(b)],x,mode);pz,ln=old.posterior(p,z,q0,V);_,lt=old.posterior(np.ones(1),z,q0[y:y+1],V);_,lnull=old.posterior(np.ones(1),z,q1[y:y+1],V1);rho=1.;s=old.summary(p,old.kernel(doc['O73'],b,'RES',mode,9),base)
     else:
      pz,ln,rho=posterior(p,z,mu,S,H,m['epsilon'],kind,x0);_,lt,_=posterior(np.ones(1),z,mu[y:y+1],S,H,m['epsilon'],kind,x0);_,lnull,_=posterior(np.ones(1),z,mu0[y:y+1],S0,H0,m0['epsilon'],kind,x00);s=summary(p,kernel(doc,b,mode,kind,12),base,False)
     u=pz@U;i=max(range(3),key=lambda i:(u[i],i==0,-r['moves'][i]));ss[op,kind]=s;pp[op,kind]=i;rr[op,kind]=rho;f=w/2;key=kind+':'+mode;A=agg[key];C=cs[key]
     A['conditional_nll']-=f*lt;A['null_nll']-=f*lnull;A['observation_nll']-=f*ln;A['posterior_nll']-=f*math.log(max(float(pz[y]),1e-300));A['posterior_brier']+=f*float(np.sum((pz-np.eye(61)[y])**2));A['max_posterior_nll']=max(A['max_posterior_nll'],-math.log(max(float(pz[y]),1e-300)));A['reliability']+=f*rho
     for k in ('evsi','mi','fish','smooth'):A[k]+=f*s[k]
     A['max_martingale']=max(A['max_martingale'],s['martingale']);A['always_net']+=f*((d[i]-d[base])/4-cost/500);C['pairs']+=1;C['changed']+=i!=base;C['help']+=d[i]>d[base];C['harm']+=d[i]<d[base];C['low_reliability']+=rho<=.5
     if kind=='GAUSS':pg=pz
     if kind=='MIX':
      err=float(np.max(abs(pz-rho*pg-(1-rho)*p)));assert err<1e-10;max_mix_id=max(max_mix_id,err)
      def kl(a,b):
       return math.fsum(float(x)*math.log(float(x/y)) for x,y in zip(a,b) if x>0)
      v=kl(pz,p)-rho*kl(pg,p);assert v<1e-10;max_kl=max(max_kl,v)
      ab=summary(p,kernel(doc,b,mode,kind,12),base,True);assert ab['evsi']<=s['evsi']+1e-12
      ss[op,'ABSTAIN']=ab;pp[op,'ABSTAIN']=base if rho<=.5 else i;rr[op,'ABSTAIN']=rho;num+=1
   for pol in POLS:
    kind='O73' if pol=='O73' else 'ABSTAIN' if pol=='ABSTAIN' else kindof(pol)
    net,op=max([(0.,0),*[(ss[o,kind]['evsi']-(1 if o<7 else 2)/500,-o) for o in (() if pol=='C0' else opts(pol))]]);op=-op;i=pp[op,kind] if op else base;cost=costs[op] if op else 0;c=lc[pol];v=lv[pol]
    c['roots']+=1;c['buy']+=op!=0;c['one']+=op in (5,6);c['two']+=op in (7,8);c['physical']+=cost;c['changed']+=i!=base;c['help']+=d[i]>d[base];c['harm']+=d[i]<d[base];c['low_reliability']+=bool(op) and rr[op,kind]<=.5;c['abstained']+=pol=='ABSTAIN' and bool(op) and rr[op,kind]<=.5
    v['gain']+=w*d[i]/4;v['incremental']+=w*((d[i]-d[base])/4-cost/500);v['predicted_net']+=w*net
    for j,rho in enumerate(('FREE','MA4')):v['whole_net_'+rho]+=w*((r['ys'][j][i]-r['ys'][j][0])/2-(r['nn'][j][i]-r['nn'][j][0]+cost)/500)
  ref=fit['groups'][sp+':ALL']
  for k,v in agg.items():
   close(dict(v),ref['metrics'][k]['point'])
   if k!='PRIOR':close(dict(cs[k]),ref['metrics'][k]['counts'])
  for pol in POLS:
   close(dict(lv[pol]),ref['local'][pol]['point']);close(dict(lc[pol]),{k:v for k,v in ref['local'][pol]['counts'].items() if not k.startswith('quad')})
  groups[sp]=dict(roots=len(rs),local={k:dict(counts=dict(lc[k]),point=dict(v)) for k,v in lv.items()},metrics={k:dict(v) for k,v in agg.items()})
 fresh={family(j['opening']) for j in pl['jobs']};assert len(fresh)==60
 for l in pl['prior_locks']:
  f=ROOT/l['path'];assert sha(f)==l['sha256'];pr={family(j['opening']) for j in read(f).get('jobs',[]) if isinstance(j.get('opening'),list) and len(j['opening'])==4 and all(type(x)==int and 0<=x<49 for x in j['opening'])};assert not fresh&pr
 out=dict(counts=dict(ct),heads=heads,groups=groups,mixture_checks=num,max_mixture_identity_error=max_mix_id,max_KL_bound_violation=max_kl,prior_locks=len(pl['prior_locks']),opening_families=60,model=sha(D/'MODEL.json'))
 def scalar(x):
  if isinstance(x,np.generic):return x.item()
  raise TypeError(type(x))
 (T/'INDEPENDENT.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False,default=scalar)+'\n');print('INDEPENDENT',dict(ct),heads,'mixture_checks',num,'identity_error',max_mix_id,'KL violation',max_kl,flush=True)
if __name__=='__main__':main()
