"""Frozen O73 prior, TRAIN-only ridge and latent-independent contamination fitting."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from plan74 import D,T,P,read,sha,family
from robust74 import ATOMS,U,LAT,old,logpdf,density,posterior,fit_epsilon,params,summary,kernel,opts,kindof
from collections import Counter,defaultdict
import numpy as np,json,gzip,math,sys
sys.path.insert(0,str(P));from fit73 import fit_density
POLS=('C0','O73','GAUSS','STUDENT','MIX','MIX1','MIXPAIR','ABSTAIN')
def weights(rs):
 n=Counter((r['source'],r['domain']) for r in rs);return np.array([1/(len(n)*n[r['source'],r['domain']]) for r in rs])
def atom(r):return ATOMS.index(tuple(r['d']))
def fit(tr,parent):
 X=np.array([r['x'] for r in tr]);w=weights(tr);n=len(tr);assert abs(w.sum()-1)<1e-12
 Y=np.array([atom(r) for r in tr]);lat=LAT[Y];center=w@X
 doc=dict(O73=parent,channels={},null={},plan=sha(D/'PLAN.json'),dev_lock=sha(T/'DEV_LOCK.json'),hist_data=sha(P/'DATA.json.gz'))
 audit={}
 for op in (5,6):
  Z=np.array([old.signal(r['obs'][str(op)]['v'],r['obs'][str(op)]['pred'],'RES','full') for r in tr]);audit[str(op)]={}
  for kind,h in [('channels',lat),('null',np.zeros_like(lat))]:
   m,a=fit_density(X,Z,w,center,h);B=np.asarray(m['coef']);sc=np.asarray(m['scale']);S=np.diag(sc)@np.asarray(m['cov'])@np.diag(sc);H=np.diag(np.maximum(.25,4*np.sqrt(np.diag(S)))**2)
   base=(np.column_stack((np.ones(n),X-center))@B[:67])*sc
   mu=base+(h@B[67:])*sc
   lg=logpdf(Z,mu,S,'GAUSS');lh=logpdf(Z,base,H,'STUDENT');eps,g=fit_epsilon(lg,lh,w,n)
   assert abs(g)<1e-8
   m.update(background=H.tolist(),epsilon=eps);doc[kind][str(op)]=m
   audit[str(op)][kind]=dict(ridge=a,epsilon=eps,epsilon_gradient=g,core_scatter=S.tolist(),background=H.tolist(),train_contam_responsibility=float(w@np.exp(lh+math.log(eps)-np.logaddexp(lg+math.log1p(-eps),lh+math.log(eps)))))
 return doc,audit
def prior(r,doc):
 p0=doc['O73'];a,b=old.marginals(r['x'],p0);u=[0.,float(a@np.arange(-4,5)/4),float(b@np.arange(-4,5)/4)];base=max(range(3),key=lambda i:(u[i],i==0,-r['moves'][i]));p,inf=old.couple(a,b,p0['reference'])
 assert p is not None and (p@U).max()-(p@U)[base]<=1e-10;return p,base,inf
def evaluate(rs,doc,conv=False):
 met=defaultdict(Counter);local=defaultdict(Counter);counts=defaultdict(Counter);lc=defaultdict(Counter);ip=Counter();qerr=defaultdict(float);quad=defaultdict(Counter);tails=defaultdict(list);records=[]
 # Higher-order kernels are scoped per op/mode/variant to reduce memory; build state tables at order12 first.
 for r,w in zip(rs,weights(rs)):
  w=float(w);p,b,inf=prior(r,doc);y=atom(r);u=np.array([0,*[v/4 for v in r['d']]]);ip['ok']+=1;ip['max_iter']=max(ip['max_iter'],inf['iterations']);ip['max_residual']=max(ip['max_residual'],inf['residual'])
  met['PRIOR']['nll']-=w*math.log(p[y]);met['PRIOR']['brier']+=w*float(np.sum((p-np.eye(61)[y])**2));met['PRIOR']['oracle_regret']+=w*float(u.max()-u[b])
  ss={};actions={};costs={};rhos={}
  for op in (5,6,7,8):
   k=op if op<7 else op-2;mode='single' if op<7 else 'full';obs=r['obs'][str(k)];z=old.signal(obs['v'],obs['pred'],'RES',mode);cost=obs['first_physical'] if op<7 else obs['physical'];costs[op]=cost
   mu,S,H,x0=params(doc['channels'][str(k)],r['x'],mode);m0,S0,H0,x00=params(doc['null'][str(k)],r['x'],mode)
   for kind in ('GAUSS','STUDENT','MIX','O73'):
    if kind=='O73':
     m,Sold=old.model_params(doc['O73']['channels']['RES'][str(k)],r['x'],mode);p1,ln=old.posterior(p,z,m,Sold);_,ltrue=old.posterior(np.ones(1),z,m[y:y+1],Sold);m0old,S0old=old.model_params(doc['O73']['null']['RES'][str(k)],r['x'],mode);_,lnull=old.posterior(np.ones(1),z,m0old[y:y+1],S0old);rho=1.;s=old.quad(p,old.kernel(doc['O73'],k,'RES',mode,9),b)
    else:
     e=doc['channels'][str(k)]['epsilon'];e0=doc['null'][str(k)]['epsilon'];p1,ln,rho=posterior(p,z,mu,S,H,e,kind,x0);_,ltrue,_=posterior(np.ones(1),z,mu[y:y+1],S,H,e,kind,x0);_,lnull,_=posterior(np.ones(1),z,m0[y:y+1],S0,H0,e0,kind,x00);s=summary(p,kernel(doc,k,mode,kind,12),b)
    v=p1@U;i=max(range(3),key=lambda j:(v[j],j==0,-r['moves'][j]));ss[op,kind]=s;actions[op,kind]=i;rhos[op,kind]=rho
    key=kind+':'+mode;f=w/2;a=met[key];c=counts[key]
    a['conditional_nll']-=f*ltrue;a['null_nll']-=f*lnull;a['observation_nll']-=f*ln;a['posterior_nll']-=f*math.log(max(float(p1[y]),1e-300));a['posterior_brier']+=f*float(np.sum((p1-np.eye(61)[y])**2));a['max_posterior_nll']=max(a['max_posterior_nll'],-math.log(max(float(p1[y]),1e-300)));a['reliability']+=f*rho
    for name in ('evsi','mi','fish','smooth'):a[name]+=f*s[name]
    a['max_martingale']=max(a['max_martingale'],s['martingale']);a['always_net']+=f*float(u[i]-u[b]-cost/500);c['pairs']+=1;c['changed']+=i!=b;c['help']+=u[i]>u[b];c['harm']+=u[i]<u[b];c['low_reliability']+=rho<=.5
    if mode=='full':
     tails[key].append(dict(source=r['source'],id=r['id'],op=k,true_d=r['d'],conditional_nll=-ltrue,weighted_nll=-f*ltrue,posterior_nll=-math.log(max(float(p1[y]),1e-300)),rho=rho))
    if kind=='MIX':
     ss[op,'ABSTAIN']=summary(p,kernel(doc,k,mode,kind,12),b,True);actions[op,'ABSTAIN']=b if rho<=.5 else i;rhos[op,'ABSTAIN']=rho
  def choose(pol,table):
   if pol=='C0':return 0,0.
   kind='O73' if pol=='O73' else 'ABSTAIN' if pol=='ABSTAIN' else kindof(pol)
   net,op=max([(0.,0),*[(table[o,kind]['evsi']-(1 if o<7 else 2)/500,-o) for o in opts(pol)]])
   return -op,net
  selected={}
  for pol in POLS:
   op,net=choose(pol,ss);k='O73' if pol=='O73' else 'ABSTAIN' if pol=='ABSTAIN' else kindof(pol);i=actions[op,k] if op else b;c=lc[pol];a=local[pol];cost=costs[op] if op else 0
   c['roots']+=1;c['buy']+=op!=0;c['one']+=op in (5,6);c['two']+=op in (7,8);c['physical']+=cost;c['changed']+=i!=b;c['help']+=u[i]>u[b];c['harm']+=u[i]<u[b];c['low_reliability']+=bool(op) and rhos[op,k]<=.5;c['abstained']+=pol=='ABSTAIN' and bool(op) and rhos[op,k]<=.5
   a['gain']+=w*float(u[i]);a['incremental']+=w*float(u[i]-u[b]-cost/500);a['predicted_net']+=w*net
   for j,rho in enumerate(('FREE','MA4')):a['whole_net_'+rho]+=w*((r['ys'][j][i]-r['ys'][j][0])/2-(r['nn'][j][i]-r['nn'][j][0]+cost)/500)
   selected[pol]=op
  if conv:records.append((r,p,b,ss,selected))
 # Compute higher orders one kernel at a time (avoid caching gigabytes).
 if conv:
  high={n:[{} for _ in records] for n in (20,32)}
  for op in (5,6,7,8):
   k=op if op<7 else op-2;mode='single' if op<7 else 'full'
   for kind in ('GAUSS','STUDENT','MIX'):
    for n in (20,32):
     K=kernel(doc,k,mode,kind,n)
     for idx,(r,p,b,ss,sel) in enumerate(records):
      a=summary(p,K,b);high[n][idx][op,kind]=a
      if kind=='MIX':high[n][idx][op,'ABSTAIN']=summary(p,K,b,True)
     import robust74;robust74._CACHE.pop((id(doc),k,mode,kind,n));del K
   for idx,(r,p,b,ss,sel) in enumerate(records):
    for kind in ('GAUSS','STUDENT','MIX','ABSTAIN'):
     a=ss[op,kind];v=high[20][idx][op,kind];t=high[32][idx][op,kind];key=f'{kind}:{mode}'
     qerr[key+':12-32']=max(qerr[key+':12-32'],abs(a['evsi']-t['evsi']));qerr[key+':20-32']=max(qerr[key+':20-32'],abs(v['evsi']-t['evsi']));quad[key]['max_martingale32']=max(quad[key]['max_martingale32'],t['martingale']);quad[key]['tested']+=1
  for idx,(r,p,b,ss,sel) in enumerate(records):
   for pol in POLS[2:]:
    a,_=choose(pol,high[20][idx]);v,_=choose(pol,high[32][idx]);lc[pol]['quad12_32_disagree']+=sel[pol]!=v;lc[pol]['quad20_32_disagree']+=a!=v
 return dict(ipf=dict(ip),metrics={k:dict(point=dict(v),counts=dict(counts[k])) for k,v in met.items()},local={k:dict(point=dict(v),counts=dict(lc[k])) for k,v in local.items()},quadrature=dict(qerr),quadrature_martingale={k:dict(v) for k,v in quad.items()},tails={k:sorted(v,key=lambda z:z['weighted_nll'],reverse=True)[:3] for k,v in tails.items()})
def main():
 pl=read(D/'PLAN.json');parent=read(P/'MODEL.json')
 with gzip.open(T/'DEV_AUDIT.json.gz','rt') as f:aud=json.load(f)
 assert len(aud['rows'])==418 and aud['lock_sha256']==sha(T/'DEV_LOCK.json')
 with gzip.open(P/'DATA.json.gz','rt') as f:hist=[r for r in json.load(f) if r['split']=='TRAIN']
 assert len(hist)==891
 cf={family(j['source_opening']) for j in pl['roots'] if j['split']!='TRAIN'};cb={family(j['history']) for j in pl['roots'] if j['split']!='TRAIN'}
 rows=[];ex=[]
 for r in hist:
  # Retain two historical source cohorts, distinct from current new data.
  r['source']='H73_'+r['source']
  if tuple(r['family_key']) in cf or tuple(r['board']) in cb:ex.append([r['source'],r['id']]);continue
  rows.append(r)
 for r in sorted(aud['rows'],key=lambda r:r['id']):
  j=pl['roots'][r['id']];f=family(j['source_opening']);b=family(j['history']);assert r['split']==j['split']
  if r['split']=='TRAIN' and (f in cf or b in cb):ex.append(['NEW',r['id']]);continue
  r.update(source='NEW',family_key=list(f),board=list(b));rows.append(r)
 tr=[r for r in rows if r['split']=='TRAIN'];ca=[r for r in rows if r['split']=='CAL'];lt=[r for r in rows if r['split']=='LOCALTEST']
 for k in ('family_key','board'):assert not {tuple(r[k]) for r in tr}&{tuple(r[k]) for r in ca+lt}
 doc,a=fit(tr,parent);(D/'MODEL.json').write_text(json.dumps(doc,indent=2,sort_keys=True,allow_nan=False)+'\n')
 with gzip.open(T/'DATA.json.gz','wt',compresslevel=6) as f:json.dump(rows,f,allow_nan=False,separators=(',',':'))
 out={};splits={}
 for sp,rr in [('TRAIN',tr),('CAL',ca),('LOCALTEST',lt)]:
  splits[sp]=dict(roots=len(rr),families=len({tuple(r['family_key']) for r in rr}),source=dict(Counter(r['source'] for r in rr)))
  # TRAIN diagnostics only pooled; holdout each pooled and domain-specific.
  for dom in (('ALL',) if sp=='TRAIN' else ('ALL','MAIN','ARCHIVE','NOVEL','TRANSFER')):
   rs=[r for r in rr if dom=='ALL' or r['domain']==dom]
   if rs:out[sp+':'+dom]=evaluate(rs,doc,conv=sp!='TRAIN' and dom=='ALL')
   print('FIT_GROUP',sp,dom,len(rs),flush=True)
 def scalar(x):
  if isinstance(x,np.generic):return x.item()
  raise TypeError(type(x))
 f=dict(splits=splits,excluded=ex,fit=a,groups=out,model_sha256=sha(D/'MODEL.json'),dev_lock=sha(T/'DEV_LOCK.json'))
 (T/'FIT.json').write_text(json.dumps(f,indent=2,sort_keys=True,allow_nan=False,default=scalar)+'\n')
 print('FIT',splits,'excluded',ex,'model',sha(D/'MODEL.json'),flush=True)
 for k in ('CAL:ALL','LOCALTEST:ALL'):print(k,out[k]['local'],out[k]['quadrature'],flush=True)
if __name__=='__main__':main()
