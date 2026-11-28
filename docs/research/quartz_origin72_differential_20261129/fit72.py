"""Fit joint 61-atom mean outcome prior and raw/residual pair likelihoods."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from plan72 import D,T,P,read,sha,family
from joint72 import ATOMS,U,prev,prior,likelihood,basis,compress,summary,category
from collections import Counter,defaultdict
import numpy as np,json,gzip,math,sys
sys.path.insert(0,str(P));from fit71 import optimize,soft,GRID
POLICIES=('J0','SINGLE','PAIR','DIFF','COMMON','RAW','JOINT')
def data(rr):
 N=Counter(r['domain'] for r in rr);w=np.array([1/(len(N)*N[r['domain']]) for r in rr])
 return np.array([r['x'] for r in rr]),np.array([ATOMS.index(tuple(r['d'])) for r in rr]),w
def fit(tr,ca):
 X,Y,w=data(tr);C,V,cw=data(ca);n=len(tr);assert abs(w.sum()-1)<1e-12
 p=(np.bincount(Y,weights=w*n,minlength=61)+.5)/(n+30.5);off=np.log(p)
 W,a=optimize(X,Y,w,off,61,2026112972)
 grid=[(t,float(-cw@np.log(soft((C@W.T+off)/t)[np.arange(len(V)),V]))) for t in GRID];temp=min(grid,key=lambda v:(v[1],abs(v[0]-1),v[0]))[0]
 center=(w@X).tolist();H=np.array([basis(x,center)[y] for x,y in zip(X,Y)])
 ch={};aud={}
 for kind in ('RAW','RES'):
  ch[kind]={};aud[kind]={}
  for op in (5,6):
   Z=np.array([category(r['obs'][str(op)][kind.lower()],'full') for r in tr])
   count=np.bincount(Z,weights=w*n,minlength=9)+.5;offset=np.log(count/count.sum())
   A,b=optimize(H,Z,w,offset,9,2026112972+op+(10 if kind=='RES' else 0))
   ch[kind][str(op)]=dict(offset=offset.tolist(),coef=A.tolist(),center=center);aud[kind][str(op)]=dict(b,weighted_count=count.tolist())
 return dict(offset=off.tolist(),coef=W.tolist(),temperature=temp,prior=p.tolist(),channels=ch),dict(prior=a,channels=aud,temperature_grid=grid,classes=np.bincount(Y,minlength=61).tolist())
def groups(rr,md):
 X,Y,w=data(rr);out=defaultdict(Counter);counts=defaultdict(Counter);local=defaultdict(Counter);lc=defaultdict(Counter)
 for r,x,y,wt in zip(rr,X,Y,w):
  p=prior(md,x);u=p@U;ms=r['moves'];actual=np.array([0,*[d/4 for d in r['d']]]);base=max(range(3),key=lambda i:(u[i],i==0,-ms[i]));post={};ss={}
  out['PRIOR']['nll']-=wt*math.log(p[y]);out['PRIOR']['brier']+=wt*np.sum((p-np.eye(61)[y])**2);out['PRIOR']['oracle_regret']+=wt*(max(actual)-actual[base]);counts['PRIOR']['roots']+=1;counts['PRIOR']['switch']+=base!=0
  for op in (5,6):
   obs=r['obs'][str(op)]
   for raw in ('RAW','RES'):
    L=likelihood(md,x,op,raw);z=obs[raw.lower()];full=summary(p,L)
    for mode in (('full',) if raw=='RAW' else ('full','single','diff','common')):
     M=compress(L,mode);s=summary(p,M);assert s['evsi']<=full['evsi']+1e-12;assert s['mi']<=full['mi']+1e-12
     k=category(z,mode);a=out[raw+':'+mode];c=counts[raw+':'+mode];v=p*M[:,k]/s['q'][k]
     a['conditional_nll']-=wt/2*math.log(M[y,k]);a['obs_nll']-=wt/2*math.log(s['q'][k]);a['posterior_nll']-=wt/2*math.log(v[y]);a['posterior_brier']+=wt/2*np.sum((v-np.eye(61)[y])**2)
     for nm in ('evsi','mi','fish','smooth'):a[nm]+=wt/2*s[nm]
     a['compression_value_loss']+=wt/2*(full['evsi']-s['evsi']);a['compression_mi_loss']+=wt/2*(full['mi']-s['mi'])
     idx=max(range(3),key=lambda i:(s['after'][k][i],i==0,-ms[i]));cost=obs['first_physical'] if mode=='single' else obs['physical']
     c['pairs']+=1;c['signaling_change']+=idx!=base;c['cross_target']+=idx!=base and idx not in (0,op-4);c['help']+=actual[idx]>actual[base];c['harm']+=actual[idx]<actual[base]
     a['always_net']+=wt/2*(actual[idx]-actual[base]-cost/500)
     ss[op,raw,mode]=s;post[op,raw,mode]=(idx,cost)
  for pol in POLICIES:
   opts=[] if pol=='J0' else [(5,'RES','single'),(6,'RES','single')] if pol=='SINGLE' else [(5,'RES','single'),(6,'RES','single'),(5,'RES','full'),(6,'RES','full')] if pol=='JOINT' else [(i,'RAW' if pol=='RAW' else 'RES','diff' if pol=='DIFF' else 'common' if pol=='COMMON' else 'full') for i in (5,6)]
   def net(k):return ss[k]['evsi']-(1 if k[2]=='single' else 2)/500
   buy=max(opts,key=lambda k:(net(k),-k[0]-(2 if k[2]!='single' else 0))) if opts else None
   if buy is not None and net(buy)<=0:buy=None
   idx,cost=post[buy] if buy else (base,0);a=local[pol];c=lc[pol]
   c['roots']+=1;c['buy']+=buy is not None;c['one']+=buy is not None and buy[2]=='single';c['two']+=buy is not None and buy[2]!='single';c['physical']+=cost;c['changed']+=idx!=base;c['help']+=actual[idx]>actual[base];c['harm']+=actual[idx]<actual[base];c['switch']+=idx!=0;c['cross_target']+=buy is not None and idx!=base and idx not in (0,buy[0]-4)
   a['gain']+=wt*actual[idx];a['root_net']+=wt*(actual[idx]-cost/500);a['incremental']+=wt*(actual[idx]-actual[base]-cost/500)
   for k,rho in enumerate(('FREE','MA4')):
    a['gain_'+rho]+=wt*(r['ys'][k][idx]-r['ys'][k][0])/2
    a['whole_net_'+rho]+=wt*((r['ys'][k][idx]-r['ys'][k][0])/2-(r['nn'][k][idx]-r['nn'][k][0]+cost)/500)
 return dict(metrics={k:dict(point=dict(v),counts=dict(counts[k])) for k,v in out.items()},local={k:dict(point=dict(v),counts=dict(lc[k])) for k,v in local.items()})
def main():
 plan=read(D/'PLAN.json');lock=read(T/'DEV_LOCK.json')
 with gzip.open(T/'DEV_AUDIT.json.gz','rt') as f:a=json.load(f)
 assert len(a['rows'])==804 and a['lock_sha256']==sha(T/'DEV_LOCK.json')
 cf={family(j['source_opening']) for j in plan['roots'] if j['split']!='TRAIN'};cb={family(j['history']) for j in plan['roots'] if j['split']!='TRAIN'}
 rows=[];excluded=[]
 for r in sorted(a['rows'],key=lambda r:r['id']):
  j=plan['roots'][r['id']];f=family(j['source_opening']);b=family(j['history'])
  assert r['split']==j['split'] and r['domain']==j['domain']
  if r['split']=='TRAIN' and (f in cf or b in cb):excluded.append(r['id']);continue
  r.update(family_key=list(f),board=list(b));rows.append(r)
 tr=[r for r in rows if r['split']=='TRAIN'];ca=[r for r in rows if r['split']=='CAL'];lt=[r for r in rows if r['split']=='LOCALTEST']
 assert not {tuple(r['family_key']) for r in tr}&{tuple(r['family_key']) for r in ca+lt} and not {tuple(r['board']) for r in tr}&{tuple(r['board']) for r in ca+lt}
 md,fit0=fit(tr,ca);doc=dict(joint=md,O71=read(P/'MODEL.json'),plan=sha(D/'PLAN.json'),dev_lock=sha(T/'DEV_LOCK.json'))
 (D/'MODEL.json').write_text(json.dumps(doc,indent=2,sort_keys=True)+'\n')
 out={};splits={}
 for sp,rr in [('TRAIN',tr),('CAL',ca),('LOCALTEST',lt)]:
  splits[sp]=dict(roots=len(rr),families=len({tuple(r['family_key']) for r in rr}))
  for dom in ('ALL','MAIN','ARCHIVE','NOVEL','TRANSFER'):
   rs=[r for r in rr if dom=='ALL' or r['domain']==dom]
   if rs:out[sp+':'+dom]=groups(rs,md)
 out0=dict(fit=fit0,splits=splits,excluded=excluded,groups=out,model_sha256=sha(D/'MODEL.json'),dev_lock=sha(T/'DEV_LOCK.json'))
 (T/'FIT.json').write_text(json.dumps(out0,indent=2,sort_keys=True,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else (_ for _ in ()).throw(TypeError(type(x))))+'\n')
 with gzip.open(T/'DATA.json.gz','wt',compresslevel=6) as f:json.dump(rows,f,allow_nan=False,separators=(',',':'))
 print('FIT',splits,'excluded',excluded,'grad',fit0['prior']['grad'],temp if False else md['temperature'],flush=True)
 for k in ('CAL:ALL','LOCALTEST:ALL'):print(k,out[k],flush=True)
if __name__=='__main__':main()
