"""Train-only entropic reference and continuous operation-specific Gaussian likelihood."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from plan73 import D,T,P,read,sha,family
from entropic73 import ATOMS,U,LAT,A,marginals,couple,posterior,model_params,signal,quad,kernel,opts
from collections import Counter,defaultdict
import numpy as np,json,gzip,math
POLICIES=('C0','SINGLE','PAIR','DIFF','COMMON','RAW','JOINT')
MODES=(('RES','single'),('RES','full'),('RES','diff'),('RES','common'),('RAW','full'))
def weights(rr):
 n=Counter((r['source'],r['domain']) for r in rr);return np.array([1/(len(n)*n[r['source'],r['domain']]) for r in rr])
def atom(r):return ATOMS.index(tuple(r['d']))
def fit_density(X,Y,w,center,latent):
 Z=np.asarray(Y);scale=np.maximum(np.sqrt(w@((Z-w@Z)**2)),1e-5);Z=Z/scale
 H=np.column_stack((np.ones(len(X)),X-center,latent));G=H.T@(w[:,None]*H);pen=np.eye(H.shape[1])*.02;pen[0,0]=0
 C=np.linalg.solve(G+pen,H.T@(w[:,None]*Z));err=Z-H@C;V=err.T@(w[:,None]*err);S=.9*V+.1*np.diag(np.diag(V));l,O=np.linalg.eigh(S);S=(O*np.maximum(l,1e-6))@O.T
 residual=float(np.max(abs((G+pen)@C-H.T@(w[:,None]*Z))))
 assert residual<1e-10 and np.linalg.eigvalsh(S).min()>=1e-6-1e-12
 return dict(coef=C.tolist(),scale=scale.tolist(),center=center.tolist(),cov=S.tolist()),dict(normal_eq_residual=residual,rank=int(np.linalg.matrix_rank(H)),cov_unshrunk=V.tolist(),eigen_before=l.tolist(),eigen_after=np.linalg.eigvalsh(S).tolist(),scale=scale.tolist())
def fit(tr):
 X=np.array([r['x'] for r in tr]);w=weights(tr);n=len(tr);assert abs(w.sum()-1)<1e-12
 y=np.array([atom(r) for r in tr]);lat=LAT[y];ref=(np.bincount(y,weights=w*n,minlength=61)+.5)/(n+30.5);center=w@X
 ch={};null={};audit={}
 for kind in ('RAW','RES'):
  ch[kind]={};null[kind]={};audit[kind]={}
  for op in (5,6):
   z=np.array([signal(r['obs'][str(op)]['v'],r['obs'][str(op)]['pred'],kind,'full') for r in tr])
   ch[kind][str(op)],a=fit_density(X,z,w,center,lat);null[kind][str(op)],b=fit_density(X,z,w,center,np.zeros_like(lat))
   audit[kind][str(op)]=dict(full=a,null=b)
 return ref.tolist(),ch,null,audit
def choose_base(r,doc):
 a,b=marginals(r['x'],doc);u=[0,float(a@np.arange(-4,5)/4),float(b@np.arange(-4,5)/4)];ms=r['moves']
 return max(range(3),key=lambda i:(u[i],i==0,-ms[i])),u,a,b
def kl(p,q):
 return float(np.sum(p*np.log(p/q)))
def evaluate(rr,doc,convergence=False):
 w=weights(rr);met=defaultdict(Counter);ct=defaultdict(Counter);local=defaultdict(Counter);lc=defaultdict(Counter);ip=Counter();margerr=0.;quaderr=defaultdict(float);conv=defaultdict(Counter);examples=[]
 for r,wt in zip(rr,w):
  wt=float(wt);x=np.asarray(r['x']);y=atom(r);d=np.array([0,*[d/4 for d in r['d']]]);base,mu,a,b=choose_base(r,doc);p,info=couple(a,b,doc['reference']);ip[info['status']]+=1
  ip['iterations']+=info['iterations'];ip['max_iter']=max(ip['max_iter'],info['iterations']);ip['min_slack']=min(ip.get('min_slack',1.),info['slack'])
  if p is None:continue
  margerr=max(margerr,info['residual']);u=p@U;assert u.max()-u[base]<=1e-10
  m=met['PRIOR'];m['nll']-=wt*math.log(p[y]);m['brier']+=wt*float(np.sum((p-np.eye(61)[y])**2));m['oracle_regret']+=wt*float(d.max()-d[base]);m['kl_reference']+=wt*info['kl'];ct['PRIOR']['roots']+=1
  ss={};pp={};postobs={}
  for op in (5,6):
   o=r['obs'][str(op)]
   for kind,mode in MODES:
    model=doc['channels'][kind][str(op)];z=signal(o['v'],o['pred'],kind,mode);means,S=model_params(model,x,mode)
    pz,ln=posterior(p,z,means,S);u0=pz@U;idx=max(range(3),key=lambda i:(u0[i],i==0,-r['moves'][i]))
    # Conditional density for actual outcome atom, null has identical means across all atoms.
    _,lntrue=posterior(np.ones(1),z,means[y:y+1],S)
    m0,S0=model_params(doc['null'][kind][str(op)],x,mode);_,lnnull=posterior(np.ones(1),z,m0[y:y+1],S0)
    s=quad(p,kernel(doc,op,kind,mode,9),base);key=kind+':'+mode;f=wt/2;z0=met[key];c0=ct[key]
    z0['conditional_nll']-=f*lntrue;z0['null_nll']-=f*lnnull;z0['observation_nll']-=f*ln;z0['posterior_nll']-=f*math.log(max(float(pz[y]),1e-300));z0['posterior_brier']+=f*float(np.sum((pz-np.eye(61)[y])**2))
    for k in ('evsi','mi','fish','smooth'):z0[k]+=f*s[k]
    z0['max_martingale']=max(z0['max_martingale'],s['martingale']);cost=o['first_physical'] if mode=='single' else o['physical'];z0['always_net']+=f*float(d[idx]-d[base]-cost/500)
    c0['pairs']+=1;c0['changed']+=idx!=base;c0['help']+=d[idx]>d[base];c0['harm']+=d[idx]<d[base];c0['other_target']+=idx!=base and idx not in (0,op-4);c0['above_price']+=s['evsi']>(1 if mode=='single' else 2)/500
    ss[op,kind,mode]=s;pp[op,kind,mode]=(idx,cost);postobs[op,kind,mode]=pz
    if convergence:
     s15=quad(p,kernel(doc,op,kind,mode,15),base);s21=quad(p,kernel(doc,op,kind,mode,21),base)
     quaderr[key+':9-21']=max(quaderr[key+':9-21'],abs(s['evsi']-s21['evsi']));quaderr[key+':15-21']=max(quaderr[key+':15-21'],abs(s15['evsi']-s21['evsi']))
     price=(1 if mode=='single' else 2)/500;conv[key]['tested']+=1;conv[key]['9_21_price_disagree']+=(s['evsi']>price)!=(s21['evsi']>price);conv[key]['15_21_price_disagree']+=(s15['evsi']>price)!=(s21['evsi']>price)
     conv[key]['max_martingale21']=max(conv[key]['max_martingale21'],s21['martingale'])
     ss[op,kind,mode,'21']=s21
   # Model-internal deterministic compression comparison; finite quadrature errors retained.
   for mode in ('single','diff','common'):
    t=ss[op,'RES',mode]['evsi']-ss[op,'RES','full']['evsi']
    met['RES:'+mode]['max_compression_violation']=max(met['RES:'+mode]['max_compression_violation'],t)
  def pick(pol,order):
   oo=opts(pol);sc=[]
   for op,kind,mode in oo:
    b=op if op<7 else op-2;k=(b,kind,mode);s=ss[k if order==9 else (*k,'21')]
    sc.append((s['evsi']-(1 if op<7 else 2)/500,op,k))
   return max([(0.,0,None),*sc],key=lambda x:(x[0],-x[1]))
  for pol in POLICIES:
   net,op,k=pick(pol,9);i,cost=pp[k] if op else (base,0);a0=local[pol];c0=lc[pol]
   c0['roots']+=1;c0['buy']+=op!=0;c0['one']+=op in (5,6);c0['two']+=op in (7,8);c0['physical']+=cost;c0['changed']+=i!=base;c0['help']+=d[i]>d[base];c0['harm']+=d[i]<d[base]
   a0['gain']+=wt*float(d[i]);a0['root_net']+=wt*float(d[i]-cost/500);a0['incremental']+=wt*float(d[i]-d[base]-cost/500)
   for z,rho in enumerate(('FREE','MA4')):a0['gain_'+rho]+=wt*(r['ys'][z][i]-r['ys'][z][0])/2;a0['whole_net_'+rho]+=wt*((r['ys'][z][i]-r['ys'][z][0])/2-(r['nn'][z][i]-r['nn'][z][0]+cost)/500)
   if convergence:
    h=pick(pol,21)[1];c0['quad9_21_policy_disagree']+=h!=op
   if pol=='JOINT' and op and len(examples)<8:examples.append(dict(source=r['source'],id=r['id'],op=op,base=base,choice=i,actual=d.tolist(),net=net))
 return dict(ipf=dict(ip),max_marginal_error=margerr,metrics={k:dict(point=dict(v),counts=dict(ct[k])) for k,v in met.items()},local={k:dict(point=dict(v),counts=dict(lc[k])) for k,v in local.items()},quadrature_errors=dict(quaderr),quadrature={k:dict(v) for k,v in conv.items()},examples=examples)
def main():
 plan=read(D/'PLAN.json');lock=read(T/'DEV_LOCK.json');parent=read(P/'MODEL.json')
 with gzip.open(T/'DEV_AUDIT.json.gz','rt') as f:aud=json.load(f)
 assert aud['lock_sha256']==sha(T/'DEV_LOCK.json') and len(aud['rows'])==723
 with gzip.open(P/'DATA.json.gz','rt') as f:hist=[r for r in json.load(f) if r['split']=='TRAIN']
 assert len(hist)==483
 cf={family(j['source_opening']) for j in plan['roots'] if j['split']!='TRAIN'};cb={family(j['history']) for j in plan['roots'] if j['split']!='TRAIN'};rows=[];ex=[]
 for r in hist:
  r['source']='HIST'
  if tuple(r['family_key']) in cf or tuple(r['board']) in cb:ex.append(['HIST',r['id']]);continue
  rows.append(r)
 for r in sorted(aud['rows'],key=lambda r:r['id']):
  j=plan['roots'][r['id']];f=family(j['source_opening']);b=family(j['history'])
  assert r['split']==j['split'] and r['domain']==j['domain']
  if r['split']=='TRAIN' and (f in cf or b in cb):ex.append(['NEW',r['id']]);continue
  r.update(source='NEW',family_key=list(f),board=list(b));rows.append(r)
 tr=[r for r in rows if r['split']=='TRAIN'];ca=[r for r in rows if r['split']=='CAL'];lt=[r for r in rows if r['split']=='LOCALTEST']
 assert not {tuple(r['family_key']) for r in tr}&{tuple(r['family_key']) for r in ca+lt};assert not {tuple(r['board']) for r in tr}&{tuple(r['board']) for r in ca+lt}
 ref,ch,null,a=fit(tr);doc=dict(O71=parent['O71'],reference=ref,channels=ch,null=null,plan=sha(D/'PLAN.json'),dev_lock=sha(T/'DEV_LOCK.json'),hist_data=sha(P/'DATA.json.gz'))
 (D/'MODEL.json').write_text(json.dumps(doc,indent=2,sort_keys=True,allow_nan=False)+'\n')
 out={};splits={}
 for sp,rr in [('TRAIN',tr),('CAL',ca),('LOCALTEST',lt)]:
  splits[sp]=dict(roots=len(rr),families=len({tuple(r['family_key']) for r in rr}),source=dict(Counter(r['source'] for r in rr)))
  for dom in ('ALL','MAIN','ARCHIVE','NOVEL','TRANSFER'):
   rs=[r for r in rr if dom=='ALL' or r['domain']==dom]
   if rs:out[sp+':'+dom]=evaluate(rs,doc,convergence=sp!='TRAIN' and dom=='ALL')
   print('FIT_GROUP',sp,dom,len(rs),flush=True)
 def scalar(x):
  if isinstance(x,np.generic):return x.item()
  raise TypeError(type(x))
 f=dict(splits=splits,excluded=ex,fit=a,groups=out,model_sha256=sha(D/'MODEL.json'),dev_lock=sha(T/'DEV_LOCK.json'))
 (T/'FIT.json').write_text(json.dumps(f,indent=2,sort_keys=True,allow_nan=False,default=scalar)+'\n')
 with gzip.open(T/'DATA.json.gz','wt',compresslevel=6) as f:json.dump(rows,f,allow_nan=False,separators=(',',':'))
 print('FIT',splits,'excluded',ex,'model',sha(D/'MODEL.json'),flush=True)
 for k in ('CAL:ALL','LOCALTEST:ALL'):print(k,out[k],flush=True)
if __name__=='__main__':main()
