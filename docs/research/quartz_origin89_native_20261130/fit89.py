from paths89 import D,T,P87,P88,read,sha
from data89 import labels,historical_stages
from fit83 import metrics,mean_family,cases,fixed_results
from fit87 import at
from fit88 import frozen
from selector89 import fit_gate,choose,PRICE
from collect89 import inputs,b
from ga_ops89 import _lexicase,_cross,_mutate
import json,random,collections as C,math
TOKENS=('NEXT','FULL','CAT','GAUSS','DOWN','FEP','NONE','GEO','INFO','JOINT','ADD','GLOBAL')
BASE=[['NEXT','CAT','GEO'],['NEXT','CAT','INFO'],['NEXT','CAT','JOINT'],['NEXT','CAT','ADD'],['NEXT','GAUSS'],['NEXT','DOWN','GEO'],['NEXT','FEP','INFO'],['FULL','CAT','JOINT'],['FULL','GAUSS'],['NEXT','NONE']]
def compile89(g):
 sp=dict(mode='NEXT',gate='CAT',cell='GEO')
 for t in g:
  assert t in TOKENS
  if t in ('NEXT','FULL'):sp['mode']=t
  elif t in ('CAT','GAUSS','DOWN','FEP','NONE'):sp['gate']=t
  else:sp['cell']=t
 if sp['gate'] in ('NONE','GAUSS'):sp['cell']='GLOBAL'
 if sp['gate']=='NONE':sp['mode']='NEXT'
 return sp
def one(m,r,sp,doc,ref):
 k,a,bought=choose(m,r,sp,doc,ref,b);v=at(r,a,k);v['rescued']=bought;return v
def fm(rs,vs):
 return {k:mean_family((r,v[k]) for r,v in zip(rs,vs)) for k in ('d','net','root','f','sensitivity')}
def fit_all(tr,ca,hist,p,old,doc,ref):
 fam=sorted({r['family'] for r in tr})
 cache={}
 def build(rs,sp):
  key=(tuple(sorted({r['family'] for r in rs})),json.dumps(sp,sort_keys=True))
  if key not in cache:cache[key]=fit_gate(hist+rs,sp,doc,ref,b) if sp['gate']!='NONE' else {}
  return cache[key]
 def cv(sp):
  out=[]
  for i in range(min(3,len(fam))):
   val=set(fam[i::min(3,len(fam))]);tt=[r for r in tr if r['family'] not in val];vv=[r for r in tr if r['family'] in val]
   mm=build(tt,sp);out.extend((r,one(mm,r,sp,doc,ref)) for r in vv)
  assert len(out)==len(tr);return out
 gens={f'S{i:02}':g for i,g in enumerate(BASE)};cv0={k:cv(compile89(g)) for k,g in gens.items()}
 prior={t:old['weights'].get(t,{}).get('multiplicity',8) for t in TOKENS};prior['NEXT']=old['weights']['SEQ']['multiplicity'];prior['FULL']=old['weights']['DIRECT']['multiplicity']
 weights={}
 for t in TOKENS:
  u=[mean_family((r,v['net']) for r,v in cv0[a]) for a,g in gens.items() if t in g];v=[mean_family((r,x['net']) for r,x in cv0[a]) for a,g in gens.items() if t not in g]
  d=sum(u)/len(u)-sum(v)/len(v) if u and v else 0.
  weights[t]=dict(prior=prior[t],credit=d,multiplicity=max(1,min(48,round(prior[t]*math.exp(max(-1,min(1,d/.05)))))))
 bank=[t for t in TOKENS for _ in range(weights[t]['multiplicity'])]
 canon=lambda g:json.dumps(compile89(g),sort_keys=True)
 pop=list(gens.values());scores={i:cases(cv0[a],p) for i,a in enumerate(gens)};ident={tuple(g):a for a,g in gens.items()};used={canon(g) for g in pop};rng=random.Random(202611308902);children=[]
 weak=sorted(gens,key=lambda a:(sum(cases(cv0[a],p)),a))[:3]
 for a in weak:
  for it in range(1,3001):
   partner=_lexicase(pop,scores,rng);g=_mutate(_cross(gens[a],partner,rng,6),rng,bank,6)
   if canon(g) not in used and set(g)&set(gens[a]):
    name=f'SX{len(children)}';used.add(canon(g));gens[name]=g;cv0[name]=cv(compile89(g));children.append(dict(id=name,parents=[a,ident[tuple(partner)]],genes=g,attempt=it));break
  else:raise RuntimeError(a)
 fits={};cal={};calfam={};train={};dist={}
 for a,g in gens.items():
  sp=compile89(g);mm=build(tr,sp);fits[a]=dict(spec=sp,model=mm,genes=g);v=[one(mm,r,sp,doc,ref) for r in ca];cal[a]=metrics(ca,v);calfam[a]=fm(ca,v);dist[a]=dict(stops=dict(C.Counter(str(x['k']) for x in v)),rescues=sum(x['rescued'] for x in v));z=cv0[a];train[a]=metrics([r for r,v in z],[v for r,v in z])
 vv=[frozen(r,'GEOM',doc,ref) for r in ca];refm=metrics(ca,vv);reff=fm(ca,vv)
 valid=[a for a,x in calfam.items() if x['d']>=reff['d'] and x['net']>reff['net']+1e-12 and x['sensitivity']>=reff['sensitivity']]
 selected=max(valid,key=lambda a:(calfam[a]['net'],-cal[a]['physical_nn'],a)) if valid else 'GEOM'
 ev=max([x['id'] for x in children],key=lambda a:(train[a]['net'],a))
 native=max([a for a in p['arms'] if a.startswith('M89_')],key=lambda a:(metrics(tr,fixed_results(tr,a))['net'],a))
 aliases={'CHOSEN':selected,'CAT':'S00','JOINT':'S02','ADD':'S03','GAUSS':'S04','DOWN':'S05','FEP':'S06','FULL_G':'S08','EVOLVED89':ev}
 arms=['GEOM','NATIVE_GEOM','KX5','VX2','C0','U8',native,*aliases]
 return dict(grammars=fits,weights=weights,children=children,cv=train,cal=cal,cal_family=calfam,refcal=refm,ref_family=reff,dist=dist,selected=selected,aliases=aliases,arena_arms=arms,native=native,train_n=len(tr),cal_n=len(ca),history_stages=len(hist),price=PRICE)
def main():
 p=read(D/'PLAN89.json');old=read(P88/'MODEL88.json');tr=labels('TRAIN');ca=labels('CAL');hist=historical_stages();doc,ref,_=inputs()
 z=fit_all(tr,ca,hist,p,old,doc,ref);z.update(plan=sha(D/'PLAN89.json'),binary=sha(D/'BINARY89.json'),history=sha(D/'HIST89.json.gz'),train_lock=sha(T/'TRAIN_LOCK.json'),cal_lock=sha(T/'CAL_LOCK.json'),fit=sha(D/'fit89.py'),policy=sha(D/'selector89.py'),old87_model=sha(P87/'MODEL87.json'),old88_model=sha(P88/'MODEL88.json'))
 (D/'MODEL89.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('FIT',z['train_n'],z['cal_n'],'selected',z['selected'],'ref',z['refcal'],'family',z['ref_family'],flush=True)
 for a,g in z['grammars'].items():print(a,g['genes'],'CV',z['cv'][a],'CAL',z['cal'][a],'FAMILY',z['cal_family'][a],'dist',z['dist'][a],flush=True)
 print('WEIGHTS',z['weights'],'CHILDREN',z['children'],flush=True)
if __name__=='__main__':main()
