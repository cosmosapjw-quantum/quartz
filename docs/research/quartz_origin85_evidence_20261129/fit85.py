from paths85 import D,T,P84,P83,read,sha
from data85 import labels,historical,historical_targets,unique
from policy83 import train,GROUPS
from fit83 import value,metrics,mean_family,cases,fixed_results
from fit84 import oldeval,choose_pre
from kg84 import argmax,obsfeature,PRICE
from kg85 import fit_channel,decide,update,diagnostic
from sensors85 import FID
from ga_ops85 import _lexicase,_cross,_mutate
import numpy as np,collections as C,math,random,json
TOKENS=('UNION','VISIT','PRIOR','GEOMPOOL','INFO','GEOMETRY','SEED','FREE','CORR','DIAG','MI','FEP','FORCE','Q','CORE','VEC','TRACE','ONE','TWO','FOUR','MULTI','FORWARD','JOINT')
BASE=[
 ['UNION','INFO','GEOMETRY','SEED','FREE'],
 ['UNION','INFO','GEOMETRY','SEED','CORR','Q','MULTI','FORWARD'],
 ['UNION','INFO','GEOMETRY','SEED','CORR','VEC','MULTI','FORWARD'],
 ['UNION','INFO','GEOMETRY','SEED','CORR','TRACE','MULTI','FORWARD'],
 ['UNION','INFO','GEOMETRY','SEED','DIAG','TRACE','MULTI','FORWARD'],
 ['UNION','INFO','GEOMETRY','SEED','MI','TRACE','MULTI','FORWARD'],
 ['UNION','INFO','GEOMETRY','SEED','FEP','TRACE','MULTI','FORWARD'],
 ['UNION','INFO','GEOMETRY','SEED','CORR','TRACE','MULTI','JOINT'],
 ['UNION','INFO','GEOMETRY','SEED','FORCE','TRACE','ONE'],
 ['UNION','INFO','GEOMETRY','SEED','FORCE','TRACE','TWO'],
 ['UNION','INFO','GEOMETRY','SEED','FORCE','TRACE','FOUR'],
 ['GEOMPOOL','GEOMETRY','CORR','CORE','MULTI'],
 ['VISIT','INFO','CORR','VEC','MULTI'],
 ['PRIOR','GEOMETRY','CORR','CORE','MULTI'],
 ['UNION','INFO','FREE'],
 ['UNION','CORR','TRACE','MULTI','JOINT']]
def compile85(g):
 z=dict(pool='UNION',groups=['CORE'],op='CORR',sensor='TRACE',fids=[1,2,4],method='FORWARD')
 for t in g:
  assert t in TOKENS
  if t in ('UNION','VISIT','PRIOR','GEOMPOOL'):z['pool']=t
  elif t in ('FREE','CORR','DIAG','MI','FEP','FORCE'):z['op']=t
  elif t in ('Q','CORE','VEC','TRACE'):z['sensor']=t
  elif t in ('ONE','TWO','FOUR','MULTI'):z['fids']={'ONE':[1],'TWO':[2],'FOUR':[4],'MULTI':[1,2,4]}[t]
  elif t in ('FORWARD','JOINT'):z['method']=t
  else:z['groups'].append(t)
 z['groups']=[x for x in GROUPS if x in z['groups']]
 if z['op']=='FREE':z.update(sensor='Q',fids=[],method='FORWARD')
 return z
def evaluate(model,channels,r,spec):
 ids,mu,K,t,vs=decide(model,channels,r['pre'],r['base'],r['seed'],spec)
 if t is None:a=argmax(ids,mu,r['anchor']);cost=0
 else:
  a,k=t;e=r['targets'][str(a)]['trace'];z=update(mu,K,ids,a,k,channels[str(k)],r['pre'],r['base'],e);a=argmax(ids,z,r['anchor']);cost=e[str(k)]['extra']
 x=value(r,a,False);x.update(root=cost,paid=t is not None,net=x['d']-PRICE*(x['f']+cost),sensitivity=x['sensitivity']-PRICE*cost,target=t)
 return x
def frozen84(old,r):
 g=old['grammars'][old['selected']];spec=g['spec'];model=g['model'];obs=old['obs']
 ids,mu,K,t,vs=choose_pre(model,obs,r['pre'],r['base'],r['seed'],spec)
 if t is None:a=argmax(ids,mu,r['anchor']);cost=0
 else:
  v=r['targets'][str(t)]['trace']['4'];i=ids.index(t);beta=obs['beta'];bias=float(np.dot(obsfeature(r['pre'],r['base'],t),obs['intercept']))
  z=mu+beta*K[:,i]*(v['y'][0]-bias-beta*mu[i])/(beta**2*K[i,i]+obs['noise']);a=argmax(ids,z,r['anchor']);cost=v['extra']
 x=value(r,a,False);x.update(root=cost,paid=t is not None,net=x['d']-PRICE*(x['f']+cost),sensitivity=x['sensitivity']-PRICE*cost)
 return x
def fit_all(tr,ca,hist,ht,p,ga,old,old83):
 assert all(r['regime']=='HISTORY82' for r in tr+ca+hist+ht)
 models={};channels={}
 def model(rs,spec):
  k=(tuple(sorted({r['family'] for r in rs})),tuple(spec['groups']))
  if k not in models:models[k]=train(unique(hist+rs)[0],spec['groups'])
  return models[k]
 def channel(rs,spec):
  out={}
  for k in spec['fids']:
   key=(tuple(sorted({r['family'] for r in rs})),spec['sensor'],spec['method'],k)
   if key not in channels:channels[key]=fit_channel(ht+rs,k,spec['sensor'],spec['method'])
   out[str(k)]=channels[key]
  return out
 def cv(spec):
  out=[]
  for i in range(3):
   tt=[r for r in tr if int(r['family'].split(':')[-1])%3!=i];vv=[r for r in tr if int(r['family'].split(':')[-1])%3==i]
   if not vv:continue
   mm=model(tt,spec);oo=channel(tt,spec)
   for r in vv:out.append((r,evaluate(mm,oo,r,spec)))
  assert len(out)==len(tr);return out
 gens={f'V{i:02}':g for i,g in enumerate(BASE)};cv0={a:cv(compile85(g)) for a,g in gens.items()}
 prior={t:old['weights'].get(t,{}).get('multiplicity',8) for t in TOKENS}
 weights={}
 for t in TOKENS:
  u=[mean_family((r,v['net']) for r,v in cv0[a]) for a,g in gens.items() if t in g];v=[mean_family((r,x['net']) for r,x in cv0[a]) for a,g in gens.items() if t not in g]
  d=sum(u)/len(u)-sum(v)/len(v) if u and v else 0.
  weights[t]=dict(prior=prior[t],credit=d,multiplicity=max(1,min(48,round(prior[t]*math.exp(max(-1,min(1,d/.05)))))))
 bank=[t for t in TOKENS for _ in range(weights[t]['multiplicity'])]
 canon=lambda g:json.dumps(compile85(g),sort_keys=True)
 pop=list(gens.values());scores={i:cases(cv0[a],p) for i,a in enumerate(gens)};ident={tuple(g):a for a,g in gens.items()};used={canon(g) for g in pop};rng=random.Random(202611298502);children=[]
 weak=sorted(gens,key=lambda a:(sum(cases(cv0[a],p)),a))[:6]
 for a in weak:
  for it in range(1,3001):
   partner=_lexicase(pop,scores,rng);g=_mutate(_cross(gens[a],partner,rng,10),rng,bank,10)
   if canon(g) not in used and set(g)&(set(gens[a])-{'UNION'}):
    name=f'VX{len(children)}';used.add(canon(g));gens[name]=g;cv0[name]=cv(compile85(g));children.append(dict(id=name,parents=[a,ident[tuple(partner)]],genes=g,attempt=it));break
  else:raise RuntimeError(a)
 fits={};cal={};trainm={};diags={}
 for a,g in gens.items():
  spec=compile85(g);mm=model(tr,spec);oo=channel(tr,spec);fits[a]=dict(spec=spec,model=mm,channels=oo,genes=g)
  cal[a]=metrics(ca,[evaluate(mm,oo,r,spec) for r in ca]);z=cv0[a];trainm[a]=metrics([r for r,v in z],[v for r,v in z])
  for k,o in oo.items():
   key=f"{o['sensor'] if 'sensor' in o else o['kind']}:{o['method']}:{k}"
   if key not in diags:diags[key]=dict(J=o['J'],CAL=diagnostic(o,ca))
 base=metrics(ca,[frozen84(old,r) for r in ca]);limit=metrics(ca,fixed_results(ca,'U8'))['physical_nn']
 valid=[a for a,x in cal.items() if x['d']>=base['d'] and x['net']>base['net'] and x['physical_nn']<=limit+1e-12]
 selected=max(valid,key=lambda a:(cal[a]['net'],-cal[a]['physical_nn'],a)) if valid else 'KX5'
 ev=max([x['id'] for x in children],key=lambda a:(trainm[a]['net'],a))
 native=max([a for a in p['arms'] if a.startswith('M85_')],key=lambda a:(metrics(tr,fixed_results(tr,a))['net'],a))
 aliases={'CHOSEN':selected,'NEWFREE':'V00','Q':'V01','VEC':'V02','TRACE':'V03','DIAG':'V04','MI':'V05','FEP':'V06','JOINT':'V07','FORCE1':'V08','FORCE2':'V09','FORCE4':'V10','EVOLVED85':ev}
 arena=['C0','U8','SELECT83','KX5',native,*aliases]
 return dict(grammars=fits,weights=weights,children=children,cv=trainm,cal=cal,oldcal=base,limit=limit,selected=selected,aliases=aliases,arena_arms=arena,native=native,train_n=len(tr),cal_n=len(ca),history_n=len(hist),historic_targets=sum(len(r['targets']) for r in ht),diagnostics=diags,price=PRICE)
def main():
 p=read(D/'PLAN85.json');ga=read(D/'GA85.json');old=read(P84/'MODEL84.json');old83=read(P83/'MODEL83.json');tr=labels('TRAIN');ca=labels('CAL');hist=historical();ht=historical_targets()
 z=fit_all(tr,ca,hist,ht,p,ga,old,old83)
 z.update(plan=sha(D/'PLAN85.json'),binary=sha(D/'BINARY85.json'),history=sha(D/'HIST85.json.gz'),train_lock=sha(T/'TRAIN_LOCK.json'),cal_lock=sha(T/'CAL_LOCK.json'),fit=sha(D/'fit85.py'),policy=sha(D/'kg85.py'),old_model=sha(P84/'MODEL84.json'),old83_model=sha(P83/'MODEL83.json'))
 (D/'MODEL85.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('FIT',z['train_n'],z['cal_n'],'selected',z['selected'],'aliases',z['aliases'],'native',z['native'],'KX5 cal',z['oldcal'],flush=True)
 print('WEIGHTS',z['weights'],'CHILDREN',z['children'],flush=True)
 for a,g in z['grammars'].items():print(a,g['genes'],'CV',z['cv'][a],'CAL',z['cal'][a],flush=True)
 print('DIAGNOSTICS',z['diagnostics'],flush=True)
if __name__=='__main__':main()
