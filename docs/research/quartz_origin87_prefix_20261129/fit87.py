from paths87 import D,T,P86,P85,P84,read,sha
from data87 import labels,historical,unique
from fit83 import value,metrics,mean_family,cases,fixed_results
from early87 import Trainer,choose,frozen_move,STAGES,PRICE,GROUPS
from collect87 import inputs,b
from ga_ops87 import _lexicase,_cross,_mutate
import collections as C,random,json,math
TOKENS=('INFO','GEOMETRY','SEED','MEAN','LCB','ANCHOR','PRIOR','UNION','VISIT','GEOMPOOL','PRIORPOOL','STOP0','STOP1','STOP2','STOP4','ADAPT','ENTROPY','TRANSFER','LOCAL','KX5END','OWNEND')
BASE=[
 ['PRIOR','STOP0'],['ANCHOR','STOP1'],['ANCHOR','STOP2'],['ANCHOR','STOP4'],
 ['INFO','GEOMETRY','SEED','MEAN','STOP0','TRANSFER'],
 ['INFO','GEOMETRY','SEED','MEAN','STOP1','TRANSFER'],
 ['INFO','GEOMETRY','SEED','MEAN','STOP2','TRANSFER'],
 ['INFO','GEOMETRY','SEED','MEAN','STOP4','TRANSFER'],
 ['INFO','GEOMETRY','SEED','MEAN','ADAPT','TRANSFER','KX5END'],
 ['INFO','GEOMETRY','SEED','MEAN','ADAPT','LOCAL','KX5END'],
 ['GEOMETRY','LCB','ADAPT','TRANSFER','KX5END'],
 ['INFO','MEAN','ENTROPY','TRANSFER','KX5END'],
 ['MEAN','ADAPT','TRANSFER','KX5END'],
 ['GEOMETRY','MEAN','ADAPT','TRANSFER','KX5END'],
 ['INFO','MEAN','ADAPT','TRANSFER','KX5END'],
 ['PRIORPOOL','GEOMETRY','MEAN','STOP0','TRANSFER']]
def compile87(g):
 z=dict(groups=['CORE'],pool='UNION',read='MEAN',stop='ADAPT',transfer=True,terminal='OWN')
 for t in g:
  assert t in TOKENS
  if t in GROUPS:z['groups'].append(t)
  elif t in ('UNION','VISIT','GEOMPOOL','PRIORPOOL'):z['pool']='PRIOR' if t=='PRIORPOOL' else t
  elif t in ('MEAN','LCB','ANCHOR','PRIOR'):z['read']=t
  elif t.startswith('STOP'):z['stop']=t[-1]
  elif t in ('ADAPT','ENTROPY'):z['stop']=t
  elif t in ('TRANSFER','LOCAL'):z['transfer']=t=='TRANSFER'
  else:z['terminal']='KX5' if t=='KX5END' else 'OWN'
 z['groups']=[k for k in GROUPS if k in z['groups']]
 if z['read'] in ('ANCHOR','PRIOR'):z.update(groups=['CORE'],transfer=False)
 if z['stop'] in ('0','1','2'):z['terminal']='OWN'
 return z
def at(r,a,k):
 x=value(r,a,False);c=r['stages'][str(k)]['physical']-r['root_nn'];x.update(root=c,paid=False,net=x['d']-PRICE*(x['f']+c),sensitivity=x['sensitivity']-PRICE*c,k=k);return x
def one(m,r,spec,doc,ref):k,a=choose(m,r,spec,doc,ref,b);return at(r,a,k)
def base(r,name,doc,ref):return at(r,frozen_move(r['stages']['4'],r['seed'],doc,ref,b,name),4)
def fit_all(tr,ca,hist,p,old,doc,ref):
 f=Trainer(hist,doc,ref,b)
 fam=sorted(set(r['family'] for r in tr))
 def cv(sp):
  out=[]
  for i in range(3):
   v=set(fam[i::3]);tt=[r for r in tr if r['family'] not in v];vv=[r for r in tr if r['family'] in v]
   if not vv:continue
   mm=f.build(tt,sp)
   out.extend((r,one(mm,r,sp,doc,ref)) for r in vv)
  assert len(out)==len(tr);return out
 gens={f'E{i:02}':g for i,g in enumerate(BASE)};cv0={a:cv(compile87(g)) for a,g in gens.items()}
 prior={t:old['weights'].get(t,{}).get('multiplicity',8) for t in TOKENS}
 prior['STOP0']=prior['STOP1']=prior['STOP2']=old['weights']['FREE']['multiplicity'];prior['STOP4']=old['weights']['FORCE3']['multiplicity']
 weights={}
 for t in TOKENS:
  u=[mean_family((r,v['net']) for r,v in cv0[a]) for a,g in gens.items() if t in g];v=[mean_family((r,x['net']) for r,x in cv0[a]) for a,g in gens.items() if t not in g]
  d=sum(u)/len(u)-sum(v)/len(v) if u and v else 0.
  weights[t]=dict(prior=prior[t],credit=d,multiplicity=max(1,min(48,round(prior[t]*math.exp(max(-1,min(1,d/.05)))))))
 bank=[t for t in TOKENS for _ in range(weights[t]['multiplicity'])]
 canon=lambda g:json.dumps(compile87(g),sort_keys=True)
 pop=list(gens.values());scores={i:cases(cv0[a],p) for i,a in enumerate(gens)};ident={tuple(g):a for a,g in gens.items()};used={canon(g) for g in pop};rng=random.Random(202611298702);children=[]
 weak=sorted(gens,key=lambda a:(sum(cases(cv0[a],p)),a))[:6]
 for a in weak:
  for it in range(1,3001):
   partner=_lexicase(pop,scores,rng);g=_mutate(_cross(gens[a],partner,rng,9),rng,bank,9)
   if canon(g) not in used and set(g)&set(gens[a]):
    name=f'EX{len(children)}';used.add(canon(g));gens[name]=g;cv0[name]=cv(compile87(g));children.append(dict(id=name,parents=[a,ident[tuple(partner)]],genes=g,attempt=it));break
  else:raise RuntimeError(a)
 fits={};cal={};trainm={};dist={}
 for a,g in gens.items():
  sp=compile87(g);mm=f.build(tr,sp);fits[a]=dict(spec=sp,model=mm,genes=g)
  v=[one(mm,r,sp,doc,ref) for r in ca];cal[a]=metrics(ca,v);dist[a]=dict(C.Counter(str(x['k']) for x in v));z=cv0[a];trainm[a]=metrics([r for r,v in z],[v for r,v in z])
 oldcal={name:metrics(ca,[base(r,name,doc,ref) for r in ca]) for name in ('KX5','VX2')}
 valid=[a for a,x in cal.items() if x['d']>=max(v['d'] for v in oldcal.values()) and x['net']>max(v['net'] for v in oldcal.values()) and x['physical_nn']<=min(v['physical_nn'] for v in oldcal.values())]
 selected=max(valid,key=lambda a:(cal[a]['net'],-cal[a]['physical_nn'],a)) if valid else 'KX5'
 ev=max([x['id'] for x in children],key=lambda a:(trainm[a]['net'],a))
 native=max([a for a in p['arms'] if a.startswith('M87_')],key=lambda a:(metrics(tr,fixed_results(tr,a))['net'],a))
 aliases={'CHOSEN':selected,'PRIOR0':'E00','ANCHOR1':'E01','ANCHOR2':'E02','BAYES0':'E04','BAYES1':'E05','BAYES2':'E06','BAYES4':'E07','ADAPT':'E08','LOCAL':'E09','RISK':'E10','ENTROPY':'E11','CORE':'E12','GEOM':'E13','INFO':'E14','EVOLVED87':ev}
 arena=['C0','U8','SELECT83','KX5','VX2',native,*aliases]
 return dict(grammars=fits,weights=weights,children=children,cv=trainm,cal=cal,oldcal=oldcal,dist=dist,selected=selected,aliases=aliases,arena_arms=arena,native=native,train_n=len(tr),cal_n=len(ca),history_n=len(hist),price=PRICE)
def main():
 p=read(D/'PLAN87.json');old=read(P86/'MODEL86.json');tr=labels('TRAIN');ca=labels('CAL');hist=historical();doc,ref,_=inputs()
 z=fit_all(tr,ca,hist,p,old,doc,ref)
 z.update(plan=sha(D/'PLAN87.json'),binary=sha(D/'BINARY87.json'),history=sha(D/'HIST87.json.gz'),train_lock=sha(T/'TRAIN_LOCK.json'),cal_lock=sha(T/'CAL_LOCK.json'),fit=sha(D/'fit87.py'),policy=sha(D/'early87.py'),old86_model=sha(P86/'MODEL86.json'),old85_model=sha(P85/'MODEL85.json'),old84_model=sha(P84/'MODEL84.json'))
 (D/'MODEL87.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('FIT',z['train_n'],z['cal_n'],'selected',z['selected'],'native',z['native'],'old CAL',z['oldcal'],flush=True)
 print('WEIGHTS',z['weights'],'CHILDREN',z['children'],flush=True)
 for a,g in z['grammars'].items():print(a,g['genes'],'CV',z['cv'][a],'CAL',z['cal'][a],'stops',z['dist'][a],flush=True)
if __name__=='__main__':main()
