import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from plan75 import D,T,P,read,sha,family
from typed75 import ATOMS,U,GROUP,ent,summary,table
from collections import Counter,defaultdict
import numpy as np,json,gzip,math
POLICIES=('C0','LEAF','LEAF2','FRONT','CUT','HARD','ADAPT','FRONT0')
def weights(rs):
 n=Counter(r['domain'] for r in rs)
 return np.array([1/(len(n)*n[r['domain']]) for r in rs])
def fit(tr):
 w=weights(tr);n=len(tr);ref=round(sum(r['Bcpu'] for r in tr)/sum(r['Bnn'] for r in tr));assert ref>0
 out={}
 for op in range(1,10):
  k=str(op);out[k]={};K=5 if op<=6 else 7
  for rich in (False,True):
   rs=[r for r in tr if r['rich']==rich];fallback=not rs
   if fallback:rs=tr
   N=len(rs);w=weights(rs);c=np.zeros((9,K));nn=cpu=0.
   for r,v in zip(rs,w):
    o=r['obs'][k];c[GROUP[ATOMS.index(tuple(r['d']))],o['category']]+=v*N;nn+=v*o['physical'];cpu+=v*o['cpu']
   q=(c.sum(0)+.5)/(N+.5*K);L=(c+8*q)/(c.sum(1)[:,None]+8)
   assert np.max(abs(L.sum(1)-1))<1e-12
   out[k][str(int(rich))]=dict(n=N,fallback=fallback,counts=c.tolist(),pool=q.tolist(),L=L.tolist(),physical=nn,cpu=cpu,cost=(nn+cpu/ref)/500)
 return out,ref
def base(r,doc):
 a,b=ent.marginals(r['x'],doc['O73']);v=[0.,float(a@np.arange(-4,5)/4),float(b@np.arange(-4,5)/4)];ms=r['moves'];i=max(range(3),key=lambda i:(v[i],i==0,-ms[i]));p,inf=ent.couple(a,b,doc['O73']['reference']);assert p is not None and (p@U).max()-(p@U)[i]<=1e-10;return p,i,v,inf
def eval_group(rs,doc):
 w=weights(rs);met=defaultdict(Counter);ct=defaultdict(Counter);loc=defaultdict(Counter);lc=defaultdict(Counter);ct0=Counter();ref=doc['cpu_ref_ns'];examples=[]
 for r,v in zip(rs,w):
  v=float(v);p,b,prior,inf=base(r,doc);y=ATOMS.index(tuple(r['d']));d=np.array([0,r['d'][0]/4,r['d'][1]/4]);ms=r['moves'];g=r['rich'];S={};actions={};post={};cost={}
  met['PRIOR']['nll']-=v*math.log(p[y]);met['PRIOR']['brier']+=v*np.sum((p-np.eye(61)[y])**2);met['PRIOR']['regret']+=v*(d.max()-d[b]);ct0['roots']+=1;ct0['rich']+=g;ct0['both_zero']+=r['d']==[0,0];ct0['opposed']+=r['d'][0]*r['d'][1]<0;ct0['regime_reversal']+=sum((r['ys'][0][i]-r['ys'][0][0])*(r['ys'][1][i]-r['ys'][1][0])<0 for i in (1,2))
  for op in range(1,10):
   k=str(op);o=r['obs'][k];c=o['category'];a=table(doc,op,g);L=np.array(a['L'])[GROUP];s=summary(p,L,b);q=p*L[:,c];q/=q.sum();u=q@U;i=max(range(3),key=lambda i:(u[i],i==0,-ms[i]));S[op]=s;actions[op]=i;post[op]=q;cost[op]=(o['physical']+o['cpu']/ref)/500
   key=('LEAF' if op<=3 else 'LEAF2' if op<=6 else 'FRONT');f=v/3;m=met[key];cc=ct[key]
   m['conditional_nll']-=f*math.log(L[y,c]);m['null_nll']-=f*math.log(a['pool'][c]);m['posterior_nll']-=f*math.log(q[y]);m['posterior_brier']+=f*np.sum((q-np.eye(61)[y])**2)
   for n in ('evsi','mi','fish','smooth'):m[n]+=f*s[n]
   m['expected_cost']+=f*a['cost'];m['actual_cost']+=f*cost[op];m['cpu_ns']+=f*o['cpu'];m['physical']+=f*o['physical'];m['always_net']+=f*(d[i]-d[b]-cost[op])
   cc['requests']+=1;cc['category'+str(c)]+=1;cc['changed']+=i!=b;cc['help']+=d[i]>d[b];cc['harm']+=d[i]<d[b];cc['contraction']+=o['before']!=o['after'];cc['terminal_visits']+=sum(o['terminal']);cc['nodes']+=o['nodes'];cc['replies']+=o['replies'];cc['resolved']+=o['resolved'];cc['above_price']+=s['evsi']>a['cost']
  for pol in POLICIES:
   if pol=='C0':op=0
   elif pol=='ADAPT':op=max(range(10),key=lambda i:((S[i]['evsi']-table(doc,i,g)['cost']) if i else 0.,-i))
   elif pol=='FRONT0':op=7+max((i for i in range(3) if i!=b),key=lambda i:(prior[i],i==0,-ms[i]))
   else:op=(1 if pol=='LEAF' else 4 if pol=='LEAF2' else 7)+b
   i=actions[op] if op else b;ct1=lc[pol];m=loc[pol]
   if pol=='CUT':i=b
   if pol=='HARD':
    bd=r['obs'][str(op)]['after'];s=[j for j in range(3) if bd[j][1]>bd[b][2]]
    i=max(s,key=lambda j:(bd[j][1],prior[j],-ms[j])) if s else b
   c=cost[op] if op else 0.;o=r['obs'][str(op)] if op else dict(physical=0,cpu=0)
   ct1['roots']+=1;ct1['buy']+=bool(op);ct1['leaf']+=1<=op<=3;ct1['leaf2']+=4<=op<=6;ct1['front']+=7<=op<=9;ct1['physical']+=o['physical'];ct1['cpu']+=o['cpu'];ct1['changed']+=i!=b;ct1['help']+=d[i]>d[b];ct1['harm']+=d[i]<d[b]
   m['gain']+=v*d[i];m['incremental_nn']+=v*(d[i]-d[b]-o['physical']/500);m['incremental_combined']+=v*(d[i]-d[b]-c)
   for j,rho in enumerate(('FREE','MA4')):
    m['whole_combined_'+rho]+=v*((r['ys'][j][i]-r['ys'][j][b])/2-(r['nn'][j][i]-r['nn'][j][b]+o['physical'])/500-(r['cpu'][j][i]-r['cpu'][j][b]+o['cpu'])/(500*ref))
   if pol=='ADAPT' and op and len(examples)<10:examples.append(dict(id=r['id'],op=op,chosen=i,base=b,actual=d.tolist(),net=S[op]['evsi']-table(doc,op,g)['cost']))
 return dict(counts=dict(ct0),metrics={k:dict(point=dict(v),counts=dict(ct[k])) for k,v in met.items()},local={k:dict(point=dict(v),counts=dict(lc[k])) for k,v in loc.items()},examples=examples)
def main():
 pl=read(D/'PLAN.json');parent=read(P/'MODEL.json')
 with gzip.open(T/'DEV_AUDIT.json.gz','rt') as f:a=json.load(f)
 assert len(a['rows'])==487 and a['lock_sha256']==sha(T/'DEV_LOCK.json')
 cf={family(j['source_opening']) for j in pl['roots'] if j['split']!='TRAIN'};cb={family(j['history']) for j in pl['roots'] if j['split']!='TRAIN'};rows=[];ex=[]
 for r in sorted(a['rows'],key=lambda r:r['id']):
  j=pl['roots'][r['id']];f=family(j['source_opening']);b=family(j['history']);assert r['split']==j['split'] and r['rich']==j['rich']
  if r['split']=='TRAIN' and (f in cf or b in cb):ex.append(r['id']);continue
  r.update(family_key=list(f),board=list(b));rows.append(r)
 tr=[r for r in rows if r['split']=='TRAIN'];ca=[r for r in rows if r['split']=='CAL'];lt=[r for r in rows if r['split']=='LOCALTEST']
 for k in ('family_key','board'):assert not {tuple(r[k]) for r in tr}&{tuple(r[k]) for r in ca+lt}
 ch,ref=fit(tr);doc=dict(O73=parent['O73'],channels=ch,cpu_ref_ns=ref,plan=sha(D/'PLAN.json'),dev_lock=sha(T/'DEV_LOCK.json'),parent_model_sha256=sha(P/'MODEL.json'))
 (D/'MODEL.json').write_text(json.dumps(doc,indent=2,sort_keys=True,allow_nan=False)+'\n')
 out={};splits={}
 for sp,rr in [('TRAIN',tr),('CAL',ca),('LOCALTEST',lt)]:
  splits[sp]=dict(roots=len(rr),families=len({tuple(r['family_key']) for r in rr}),rich=sum(r['rich'] for r in rr))
  for dom in ('ALL','MAIN','ARCHIVE','NOVEL','TRANSFER'):
   rs=[r for r in rr if dom=='ALL' or r['domain']==dom]
   if rs:out[sp+':'+dom]=eval_group(rs,doc)
 def scalar(x):
  if isinstance(x,np.generic):return x.item()
  raise TypeError(type(x))
 z=dict(splits=splits,excluded=ex,cpu_ref_ns=ref,groups=out,model_sha256=sha(D/'MODEL.json'),dev_lock=sha(T/'DEV_LOCK.json'))
 (T/'FIT.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False,default=scalar)+'\n')
 with gzip.open(T/'DATA.json.gz','wt',compresslevel=6) as f:json.dump(rows,f,separators=(',',':'),allow_nan=False)
 print('FIT',splits,'ex',ex,'CPU reference ns',ref,flush=True)
 for k in ('CAL:ALL','LOCALTEST:ALL'):print(k,out[k],flush=True)
if __name__=='__main__':main()
