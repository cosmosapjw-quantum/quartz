from paths84 import D,T,P83,read,sha
from data84 import labels,historical,unique
from policy83 import train,choose_action,buy,score,vector,GROUPS
from action83 import pool,feature
from fit83 import value,metrics,mean_family,cases,fixed_results
from kg84 import projected,evidence,updated,argmax,fit_observation,PRICE
from ga_ops84 import _lexicase,_cross,_mutate
import numpy as np,collections as C,math,random,json
TOKENS=('VISIT','PRIOR','GEOMPOOL','UNION','INFO','GEOMETRY','SEED','FREE','CORR','DIAG','MI','FORCE','STRONG')
BASE=[
 ['UNION','INFO','GEOMETRY','SEED','FREE'],
 ['UNION','INFO','GEOMETRY','SEED','CORR'],
 ['UNION','INFO','GEOMETRY','SEED','DIAG'],
 ['UNION','INFO','GEOMETRY','SEED','MI'],
 ['UNION','INFO','GEOMETRY','SEED','FORCE'],
 ['UNION','CORR'],['VISIT','INFO','CORR'],
 ['PRIOR','GEOMETRY','CORR'],['GEOMPOOL','GEOMETRY','CORR'],
 ['UNION','INFO','SEED','CORR','STRONG'],
 ['UNION','INFO','FREE'],['UNION','INFO','SEED','DIAG','STRONG']]
def compile84(g):
 z=dict(pool='UNION',groups=['CORE'],op='FREE',scale=1.)
 for t in g:
  assert t in TOKENS
  if t in ('VISIT','PRIOR','GEOMPOOL','UNION'):z['pool']=t
  elif t in ('FREE','CORR','DIAG','MI','FORCE'):z['op']=t
  elif t=='STRONG':z['scale']=2.
  else:z['groups'].append(t)
 z['groups']=[g for g in GROUPS if g in z['groups']]
 return z
def choose_pre(model,obs,pre,base,seed,spec):
 op=spec['op'];kind='DIAG' if op=='DIAG' else 'CORR'
 ids,mu,K,t,vs=evidence(model,obs,pre,base,seed,kind=kind,scale=spec['scale'],poolkind=spec['pool'],epistemic=.01 if op=='MI' else 0.)
 if op=='FREE':t=None
 if op=='FORCE' and vs:t=int(max(vs,key=lambda a:(round(vs[a]['net'],12),-int(a))))
 return ids,mu,K,t,vs
def evaluate(model,obs,r,spec):
 ids,mu,K,t,vs=choose_pre(model,obs,r['pre'],r['base'],r['seed'],spec)
 if t is None:a=argmax(ids,mu,r['anchor']);cost=0
 else:
  e=r['targets'][str(t)];z=updated(mu,K,ids,t,obs,r['pre'],r['base'],e['post']);a=argmax(ids,z,r['anchor']);cost=e['extra']
 x=value(r,a,False);x.update(root=cost,paid=t is not None,net=x['d']-PRICE*(x['f']+cost),sensitivity=x['sensitivity']-PRICE*cost,target=t)
 return x
def oldeval(g,r):
 m,spec=g['model'],g['spec'];paid=buy(m,r['pre'],r['base'],r['seed'],spec);a=choose_action(m,r['post' if paid else 'pre'],r['base'],r['seed'],int(paid),spec,PRICE)
 return value(r,a,paid)
def fit_all(tr,ca,hist,p,ga,old):
 assert all(r['regime']=='HISTORY82' for r in tr+ca+hist)
 models={};observations={}
 def model(rs,spec):
  k=(tuple(sorted({r['family'] for r in rs})),tuple(spec['groups']))
  if k not in models:models[k]=train(unique(hist+rs)[0],spec['groups'])
  return models[k]
 def observation(rs):
  k=tuple(sorted({r['family'] for r in rs}))
  if k not in observations:observations[k]=fit_observation(rs)
  return observations[k]
 def cv(spec):
  out=[]
  for i in range(3):
   tt=[r for r in tr if int(r['family'].split(':')[-1])%3!=i]
   vv=[r for r in tr if int(r['family'].split(':')[-1])%3==i]
   if not vv:continue
   mm=model(tt,spec);oo=observation(tt)
   for r in vv:out.append((r,evaluate(mm,oo,r,spec)))
  assert len(out)==len(tr);return out
 gens={f'K{i:02}':g for i,g in enumerate(BASE)};cv0={a:cv(compile84(g)) for a,g in gens.items()}
 # Origin83 observed grammar credits as prior; new TRAIN OOF actual intervention cost updates.
 prior={t:old['grammar_weights'].get(t,{}).get('multiplicity',8) for t in TOKENS}
 prior['CORR']=prior['DIAG']=old['grammar_weights']['ADAPT']['multiplicity'];prior['FORCE']=old['grammar_weights']['PAID']['multiplicity']
 weights={}
 for t in TOKENS:
  u=[mean_family((r,v['net']) for r,v in cv0[a]) for a,g in gens.items() if t in g];v=[mean_family((r,x['net']) for r,x in cv0[a]) for a,g in gens.items() if t not in g]
  d=sum(u)/len(u)-sum(v)/len(v) if u and v else 0.
  weights[t]=dict(prior=prior[t],credit=d,multiplicity=max(1,min(48,round(prior[t]*math.exp(max(-1,min(1,d/.05)))))))
 bank=[t for t in TOKENS for _ in range(weights[t]['multiplicity'])]
 canon=lambda g:json.dumps(compile84(g),sort_keys=True)
 pop=list(gens.values());scores={i:cases(cv0[a],p) for i,a in enumerate(gens)};ident={tuple(g):a for a,g in gens.items()};used={canon(g) for g in pop};rng=random.Random(202611298402);children=[]
 weak=sorted(gens,key=lambda a:(sum(cases(cv0[a],p)),a))[:6]
 for a in weak:
  for it in range(1,2001):
   partner=_lexicase(pop,scores,rng);g=_mutate(_cross(gens[a],partner,rng,7),rng,bank,7)
   if canon(g) not in used and set(g)&set(gens[a]):
    name=f'KX{len(children)}';used.add(canon(g));gens[name]=g;cv0[name]=cv(compile84(g));children.append(dict(id=name,parents=[a,ident[tuple(partner)]],genes=g,attempt=it));break
  else:raise RuntimeError(a)
 fits={};cal={};trainm={};o=observation(tr)
 for a,g in gens.items():
  spec=compile84(g);m=model(tr,spec);fits[a]=dict(spec=spec,model=m,genes=g)
  cal[a]=metrics(ca,[evaluate(m,o,r,spec) for r in ca])
  z=cv0[a];trainm[a]=metrics([r for r,v in z],[v for r,v in z])
 oldcal={a:metrics(ca,[oldeval(g,r) for r in ca]) for a,g in old['grammars'].items()}
 limit=metrics(ca,fixed_results(ca,'U8'))['physical_nn']
 base=oldcal[old['selected']]
 # pre-registered selection: retain frozen SELECT unless new candidate improves CAL net and payoff
 valid=[a for a,x in cal.items() if x['d']>=base['d'] and x['net']>base['net'] and x['physical_nn']<=limit+1e-12]
 selected=max(valid,key=lambda a:(cal[a]['net'],-cal[a]['physical_nn'],a)) if valid else 'SELECT83'
 ev=max([x['id'] for x in children],key=lambda a:(trainm[a]['net'],a))
 native=max([a for a in p['arms'] if a.startswith('M84_')],key=lambda a:(metrics(tr,fixed_results(tr,a))['net'],a))
 aliases={'CHOSEN':selected,'NEWFREE':'K00','CORR':'K01','DIAG':'K02','MI':'K03','FORCE':'K04','EVOLVED84':ev}
 arena=['C0','U8','SELECT83','NATIVE83','E0083',native,*aliases]
 return dict(grammars=fits,obs=o,weights=weights,children=children,cv=trainm,cal=cal,oldcal=oldcal,limit=limit,selected=selected,aliases=aliases,arena_arms=arena,native=native,train_n=len(tr),cal_n=len(ca),history_n=len(hist),price=PRICE)
def main():
 p=read(D/'PLAN84.json');ga=read(D/'GA84.json');old=read(P83/'MODEL83.json');tr=labels('TRAIN');ca=labels('CAL');hist=historical()
 z=fit_all(tr,ca,hist,p,ga,old)
 z.update(plan=sha(D/'PLAN84.json'),binary=sha(D/'BINARY84.json'),history=sha(D/'HIST84.json.gz'),train_lock=sha(T/'TRAIN_LOCK.json'),cal_lock=sha(T/'CAL_LOCK.json'),fit=sha(D/'fit84.py'),policy=sha(D/'kg84.py'),old_model=sha(P83/'MODEL83.json'))
 (D/'MODEL84.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('FIT',z['train_n'],z['cal_n'],'selected',z['selected'],'aliases',z['aliases'],'native',z['native'],'obs',z['obs'],'old SELECT cal',z['oldcal'][old['selected']],flush=True)
 print('WEIGHTS',z['weights'],'CHILDREN',z['children'],flush=True)
 for a,g in z['grammars'].items():print(a,g['genes'],'CV',z['cv'][a],'CAL',z['cal'][a],flush=True)
if __name__=='__main__':main()
