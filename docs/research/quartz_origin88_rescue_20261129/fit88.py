from paths88 import D,T,P87,P86,P85,P84,read,sha
from data88 import labels,historical_stages
from fit83 import metrics,mean_family,cases,fixed_results
from fit87 import at,base
from early87 import choose as choose87
from rescue88 import Trainer,choose,oldmodel,PRICE
from collect88 import inputs,b
from ga_ops88 import _lexicase,_cross,_mutate
import collections as C,random,json,math
TOKENS=('FROZEN','FIXED','EXPAND','CAT','GAUSS','DOWN','NONE','FEP','GEO','INFO','JOINT','ADD','GLOBAL','DIRECT','SEQ')
BASE=[
 ['FROZEN','NONE'],['FROZEN','GAUSS','DIRECT'],['FROZEN','CAT','GEO','DIRECT'],
 ['FROZEN','CAT','INFO','DIRECT'],['FROZEN','CAT','JOINT','DIRECT'],['FROZEN','CAT','ADD','DIRECT'],
 ['FROZEN','DOWN','GEO','DIRECT'],['FROZEN','FEP','INFO','DIRECT'],
 ['FROZEN','CAT','GEO','SEQ'],['FROZEN','GAUSS','SEQ'],
 ['FIXED','NONE'],['EXPAND','NONE'],['FIXED','CAT','GEO','SEQ'],['EXPAND','CAT','GEO','SEQ'],
 ['EXPAND','DOWN','JOINT','DIRECT'],['FROZEN','CAT','GLOBAL','DIRECT']]
def compile88(g):
 z=dict(support='FROZEN',gate='CAT',cell='GEO',target='DIRECT')
 for t in g:
  assert t in TOKENS
  if t in ('FROZEN','FIXED','EXPAND'):z['support']=t
  elif t in ('CAT','GAUSS','DOWN','NONE','FEP'):z['gate']=t
  elif t in ('DIRECT','SEQ'):z['target']=t
  else:z['cell']=t
 if z['gate']=='NONE':z.update(cell='GLOBAL',target='DIRECT')
 if z['gate']=='GAUSS':z['cell']='GLOBAL'
 return z
def one(m,r,sp,doc,ref):k,a=choose(m,r,sp,doc,ref,b);return at(r,a,k)
def frozen(r,name,doc,ref):
 if name in ('KX5','VX2'):return base(r,name,doc,ref)
 m=oldmodel();g=m['grammars'][m['aliases'][name]];k,a=choose87(g['model'],r,g['spec'],doc,ref,b);return at(r,a,k)
def fm(rs,vs):
 return {k:mean_family((r,v[k]) for r,v in zip(rs,vs)) for k in ('d','net','root','f','sensitivity')}
def fit_all(tr,ca,hist,p,old,doc,ref):
 f=Trainer(hist,doc,ref,b);fam=sorted(set(r['family'] for r in tr))
 def cv(sp):
  out=[]
  for i in range(3):
   ids=set(fam[i::3]);tt=[r for r in tr if r['family'] not in ids];vv=[r for r in tr if r['family'] in ids]
   if not vv:continue
   mm=f.build(tt,sp)
   out.extend((r,one(mm,r,sp,doc,ref)) for r in vv)
  assert len(out)==len(tr);return out
 gens={f'R{i:02}':g for i,g in enumerate(BASE)};cv0={a:cv(compile88(g)) for a,g in gens.items()}
 # Semantic transfer of earlier grammar credit, plus historical native credit.
 w=old['weights'];g88=read(D/'GA88.json')['weights']
 prior={t:8 for t in TOKENS};prior.update(FROZEN=w['TRANSFER']['multiplicity'],FIXED=w['PRIOR']['multiplicity'],EXPAND=w['GEOMETRY']['multiplicity'],CAT=w['LOCAL']['multiplicity'],GAUSS=w['MEAN']['multiplicity'],DOWN=w['LCB']['multiplicity'],NONE=w['STOP0']['multiplicity'],FEP=w['ENTROPY']['multiplicity'],GEO=g88['GEOM']['multiplicity'],INFO=w['INFO']['multiplicity'],JOINT=g88['FISH']['multiplicity'],ADD=8,SEQ=w['ADAPT']['multiplicity'])
 weights={}
 for t in TOKENS:
  u=[mean_family((r,v['net']) for r,v in cv0[a]) for a,g in gens.items() if t in g];v=[mean_family((r,x['net']) for r,x in cv0[a]) for a,g in gens.items() if t not in g]
  d=sum(u)/len(u)-sum(v)/len(v) if u and v else 0.
  weights[t]=dict(prior=prior[t],credit=d,multiplicity=max(1,min(48,round(prior[t]*math.exp(max(-1,min(1,d/.05)))))))
 bank=[t for t in TOKENS for _ in range(weights[t]['multiplicity'])]
 canon=lambda g:json.dumps(compile88(g),sort_keys=True)
 pop=list(gens.values());scores={i:cases(cv0[a],p) for i,a in enumerate(gens)};ident={tuple(g):a for a,g in gens.items()};used={canon(g) for g in pop};rng=random.Random(202611298802);children=[]
 weak=sorted(gens,key=lambda a:(sum(cases(cv0[a],p)),a))[:6]
 for a in weak:
  for it in range(1,3001):
   partner=_lexicase(pop,scores,rng);g=_mutate(_cross(gens[a],partner,rng,8),rng,bank,8)
   if canon(g) not in used and set(g)&set(gens[a]):
    name=f'RX{len(children)}';used.add(canon(g));gens[name]=g;cv0[name]=cv(compile88(g));children.append(dict(id=name,parents=[a,ident[tuple(partner)]],genes=g,attempt=it));break
  else:raise RuntimeError(a)
 fits={};cal={};cal_family={};trainm={};dist={}
 for a,g in gens.items():
  sp=compile88(g);mm=f.build(tr,sp);fits[a]=dict(spec=sp,model=mm,genes=g)
  v=[one(mm,r,sp,doc,ref) for r in ca];cal[a]=metrics(ca,v);cal_family[a]=fm(ca,v);dist[a]=dict(C.Counter(str(x['k']) for x in v));z=cv0[a];trainm[a]=metrics([r for r,v in z],[v for r,v in z])
 oldcal={name:metrics(ca,[frozen(r,name,doc,ref) for r in ca]) for name in ('KX5','VX2','GEOM','ENTROPY')}
 oldfam={name:fm(ca,[frozen(r,name,doc,ref) for r in ca]) for name in oldcal}
 valid=[a for a,x in cal_family.items() if x['d']>=max(oldfam[k]['d'] for k in ('KX5','VX2')) and x['net']>max(oldfam[k]['net'] for k in ('KX5','VX2')) and cal[a]['physical_nn']<=min(oldcal[k]['physical_nn'] for k in ('KX5','VX2'))]
 selected=max(valid,key=lambda a:(cal_family[a]['net'],-cal[a]['physical_nn'],a)) if valid else 'KX5'
 ev=max([x['id'] for x in children],key=lambda a:(trainm[a]['net'],a))
 native=max([a for a in p['arms'] if a.startswith('M88_')],key=lambda a:(metrics(tr,fixed_results(tr,a))['net'],a))
 aliases={'CHOSEN':selected,'NORESCUE':'R00','GAUSS':'R01','CAT':'R02','CAT_INFO':'R03','JOINT':'R04','ADD':'R05','DOWN':'R06','FEP':'R07','SEQ':'R08','SEQ_G':'R09','FIXED':'R10','EXPAND':'R11','FIXED_SEQ':'R12','EXPAND_SEQ':'R13','EVOLVED88':ev}
 arena=['C0','U8','KX5','VX2','GEOM','ENTROPY','PRIOR0','BAYES0','BAYES1','BAYES2','BAYES4',native,*aliases]
 return dict(grammars=fits,weights=weights,children=children,cv=trainm,cal=cal,cal_family=cal_family,oldcal=oldcal,oldfam=oldfam,dist=dist,selected=selected,aliases=aliases,arena_arms=arena,native=native,train_n=len(tr),cal_n=len(ca),history_stages=len(hist),price=PRICE)
def main():
 p=read(D/'PLAN88.json');old=oldmodel();tr=labels('TRAIN');ca=labels('CAL');hist=historical_stages();doc,ref,_=inputs()
 z=fit_all(tr,ca,hist,p,old,doc,ref)
 z.update(plan=sha(D/'PLAN88.json'),binary=sha(D/'BINARY88.json'),history=sha(D/'HIST88.json.gz'),train_lock=sha(T/'TRAIN_LOCK.json'),cal_lock=sha(T/'CAL_LOCK.json'),fit=sha(D/'fit88.py'),policy=sha(D/'rescue88.py'),old87_model=sha(P87/'MODEL87.json'))
 (D/'MODEL88.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('FIT',z['train_n'],z['cal_n'],'selected',z['selected'],'native',z['native'],'old CAL',z['oldcal'],'family',z['oldfam'],flush=True)
 print('WEIGHTS',z['weights'],'CHILDREN',z['children'],flush=True)
 for a,g in z['grammars'].items():print(a,g['genes'],'CV',z['cv'][a],'CAL',z['cal'][a],'FAMILY',z['cal_family'][a],'stops',z['dist'][a],flush=True)
if __name__=='__main__':main()
