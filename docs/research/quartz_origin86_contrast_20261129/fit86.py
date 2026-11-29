from paths86 import D,T,P85,P84,P83,read,sha
from data86 import labels,historical,unique
from fit83 import value,metrics,mean_family,cases,fixed_results
from fit85 import frozen84,evaluate as evaluate85
from fit84 import oldeval
from policy83 import train,GROUPS
from kg84 import projected,argmax,PRICE
from action83 import pool
from stop86 import flatten,Trainer,select,finish,choose,diagnostic,label
from ga_ops86 import _lexicase,_cross,_mutate
import numpy as np,collections as C,math,random,json
TOKENS=('INFO','GEOMETRY','SEED','FREE','REFIT','KG','DIAG','MI','FEP','FORCE1','FORCE2','FORCE3','ADAPT','FORCEADAPT','Q','DIFF','ALL','MEAN','LCB')
BASE=[
 ['FREE'],['INFO','GEOMETRY','SEED','REFIT'],
 ['INFO','GEOMETRY','SEED','KG','ALL'],['INFO','GEOMETRY','SEED','DIAG','ALL'],['INFO','GEOMETRY','SEED','MI','ALL'],['INFO','GEOMETRY','SEED','FEP','ALL'],
 ['INFO','GEOMETRY','SEED','FORCE1','ALL'],['INFO','GEOMETRY','SEED','FORCE2','ALL'],['INFO','GEOMETRY','SEED','FORCE3','ALL'],
 ['INFO','GEOMETRY','SEED','ADAPT','ALL'],['INFO','GEOMETRY','SEED','FORCEADAPT','ALL'],
 ['GEOMETRY','ADAPT','DIFF'],['INFO','ADAPT','Q'],['GEOMETRY','FORCEADAPT','DIFF','LCB']]
def compile86(g):
 z=dict(groups=['CORE'],op='ADAPT',sensor='DIFF',risk='MEAN')
 for t in g:
  assert t in TOKENS
  if t in GROUPS:z['groups'].append(t)
  elif t in ('Q','DIFF','ALL'):z['sensor']=t
  elif t in ('MEAN','LCB'):z['risk']=t
  else:z['op']=t
 z['groups']=[x for x in GROUPS if x in z['groups']]
 if z['op']=='FREE':z.update(groups=['CORE'],sensor='Q',risk='MEAN')
 elif z['op']=='REFIT':z.update(sensor='Q',risk='MEAN')
 elif z['op'] in ('KG','DIAG','MI','FEP'):z['risk']='MEAN'
 return z
def one(m,r,prs,spec):
 op=spec['op'];a=r['free'];cost=0;k=0;t=None
 if op=='REFIT':
  ids=pool(r['pre'],r['anchor']);mu,K=projected(m['refit'],r['pre'],r['base'],r['seed'],ids);a=argmax(ids,mu,r['anchor'])
 elif op!='FREE':
  t=select(m,prs,spec)
  if t is not None:
   pr=next(x for x in prs if x['b']==t);k,_=finish(m,pr,spec);cost=pr['trace'][str(k)]['extra']
   if choose(m,pr,k,spec):a=t
 x=value(r,a,False);x.update(root=cost,paid=t is not None,net=x['d']-PRICE*(x['f']+cost),sensitivity=x['sensitivity']-PRICE*cost,target=t,k=k,switched=a!=r['free'])
 return x
def fit_all(tr,ca,hist,p,ga,old85,old84,old83):
 trs=flatten(tr);cas=flatten(ca);assert trs and cas
 f=Trainer();refits={}
 def build(rs,pr,spec):
  if spec['op']=='REFIT':
   key=(tuple(sorted(set(r['family'] for r in rs))),tuple(spec['groups']))
   if key not in refits:refits[key]=train(unique(hist+rs)[0],spec['groups'])
   return dict(refit=refits[key])
  return f.build(pr,spec)
 def rootprs(r):return flatten([r])
 def cv(spec):
  fam=sorted(set(r['family'] for r in tr));out=[]
  for i in range(3):
   tt=[r for r in tr if r['family'] not in fam[i::3]];vv=[r for r in tr if r['family'] in fam[i::3]]
   if not vv:continue
   assert tt;mm=build(tt,flatten(tt),spec)
   for r in vv:out.append((r,one(mm,r,rootprs(r),spec)))
  assert len(out)==len(tr);return out
 gens={f'S{i:02}':g for i,g in enumerate(BASE)};cv0={a:cv(compile86(g)) for a,g in gens.items()}
 prior={t:old85['weights'].get(t,{}).get('multiplicity',8) for t in TOKENS}
 prior['KG']=old85['weights']['CORR']['multiplicity'];prior['FORCE1']=prior['FORCE2']=prior['FORCE3']=old85['weights']['FORCE']['multiplicity']
 weights={}
 for t in TOKENS:
  u=[mean_family((r,v['net']) for r,v in cv0[a]) for a,g in gens.items() if t in g];v=[mean_family((r,x['net']) for r,x in cv0[a]) for a,g in gens.items() if t not in g]
  d=sum(u)/len(u)-sum(v)/len(v) if u and v else 0.
  weights[t]=dict(prior=prior[t],credit=d,multiplicity=max(1,min(48,round(prior[t]*math.exp(max(-1,min(1,d/.05)))))))
 bank=[t for t in TOKENS for _ in range(weights[t]['multiplicity'])]
 canon=lambda g:json.dumps(compile86(g),sort_keys=True)
 pop=list(gens.values());scores={i:cases(cv0[a],p) for i,a in enumerate(gens)};ident={tuple(g):a for a,g in gens.items()};used={canon(g) for g in pop};rng=random.Random(202611298602);children=[]
 weak=sorted(gens,key=lambda a:(sum(cases(cv0[a],p)),a))[:6]
 for a in weak:
  for it in range(1,3001):
   partner=_lexicase(pop,scores,rng);g=_mutate(_cross(gens[a],partner,rng,9),rng,bank,9)
   if canon(g) not in used and set(g)&set(gens[a]):
    name=f'SX{len(children)}';used.add(canon(g));gens[name]=g;cv0[name]=cv(compile86(g));children.append(dict(id=name,parents=[a,ident[tuple(partner)]],genes=g,attempt=it));break
  else:raise RuntimeError(a)
 fits={};cal={};trainm={};diags={}
 for a,g in gens.items():
  spec=compile86(g);mm=build(tr,trs,spec);fits[a]=dict(spec=spec,model=mm,genes=g)
  cal[a]=metrics(ca,[one(mm,r,rootprs(r),spec) for r in ca]);z=cv0[a];trainm[a]=metrics([r for r,v in z],[v for r,v in z])
  if 'channel' in mm:diags[a]={str(k):dict(J=mm['channel'][str(k)]['J'],CAL=diagnostic(mm,cas,spec,k)) for k in (1,2,3)}
 base=metrics(ca,[frozen84(old84,r) for r in ca]);v0=old85['grammars'][old85['selected']]
 vx=metrics(ca,[evaluate85(v0['model'],v0['channels'],r,v0['spec']) for r in ca]);limit=metrics(ca,fixed_results(ca,'U8'))['physical_nn']
 valid=[a for a,x in cal.items() if x['d']>=max(base['d'],vx['d']) and x['net']>max(base['net'],vx['net']) and x['physical_nn']<=limit+1e-12]
 selected=max(valid,key=lambda a:(cal[a]['net'],-cal[a]['physical_nn'],a)) if valid else 'KX5'
 ev=max([x['id'] for x in children],key=lambda a:(trainm[a]['net'],a))
 native=max([a for a in p['arms'] if a.startswith('M86_')],key=lambda a:(metrics(tr,fixed_results(tr,a))['net'],a))
 aliases={'CHOSEN':selected,'FREE86':'S00','REFIT':'S01','PAIRKG':'S02','DIAG':'S03','MI':'S04','FEP':'S05','STOP1':'S06','STOP2':'S07','STOP3':'S08','ADAPT':'S09','FORCEADAPT':'S10','EVOLVED86':ev}
 arena=['C0','U8','SELECT83','KX5','VX2','TRACE85',native,*aliases]
 return dict(grammars=fits,weights=weights,children=children,cv=trainm,cal=cal,oldcal={'KX5':base,'VX2':vx},limit=limit,selected=selected,aliases=aliases,arena_arms=arena,native=native,train_n=len(tr),cal_n=len(ca),train_pairs=len(trs),cal_pairs=len(cas),history_n=len(hist),diagnostics=diags,price=PRICE)
def main():
 p=read(D/'PLAN86.json');ga=read(D/'GA86.json');old85=read(P85/'MODEL85.json');old84=read(P84/'MODEL84.json');old83=read(P83/'MODEL83.json');tr=labels('TRAIN');ca=labels('CAL');hist=historical()
 z=fit_all(tr,ca,hist,p,ga,old85,old84,old83)
 z.update(plan=sha(D/'PLAN86.json'),binary=sha(D/'BINARY86.json'),history=sha(D/'HIST86.json.gz'),train_lock=sha(T/'TRAIN_LOCK.json'),cal_lock=sha(T/'CAL_LOCK.json'),fit=sha(D/'fit86.py'),policy=sha(D/'stop86.py'),old85_model=sha(P85/'MODEL85.json'),old84_model=sha(P84/'MODEL84.json'),old83_model=sha(P83/'MODEL83.json'))
 (D/'MODEL86.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('FIT',z['train_n'],z['cal_n'],z['train_pairs'],z['cal_pairs'],'selected',z['selected'],'aliases',z['aliases'],'native',z['native'],'old CAL',z['oldcal'],flush=True)
 print('WEIGHTS',z['weights'],'CHILDREN',z['children'],flush=True)
 for a,g in z['grammars'].items():print(a,g['genes'],'CV',z['cv'][a],'CAL',z['cal'][a],flush=True)
if __name__=='__main__':main()
