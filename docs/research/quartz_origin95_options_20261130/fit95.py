"""Nested family-cross-fit option controller, real weighted MathHarness mutations."""
from paths95 import *
from data95 import lines,locked
from options95 import *
import weights95 as mh
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp,random,statistics,copy,collections as C
sys.path.insert(0,str(D.parent/'quartz_origin89_native_20261130'))
from ga_ops89 import _lexicase,_cross,_mutate
BASE=[['CORE','MEAN','ALL'],['FISH','MEAN','ALL'],['INTERACTION','MEAN','ALL'],['CORE','NET_LCB','ALL'],['CORE','DIAG_LCB','ALL'],['CORE','ENTROPIC','ALL'],['CORE','HURDLE','ALL'],['FISH','HURDLE','SHORT']]
FEATURES=('CORE','FISH','INTERACTION');GATES=('MEAN','NET_LCB','DIAG_LCB','ENTROPIC','HURDLE');HORIZONS=('ALL','SHORT')
def compile_genes(g):
 assert g and set(g)<=set(mh.TOKENS)
 def last(keys,default):return next((x for x in reversed(g) if x in keys),default)
 return dict(features=last(FEATURES,'CORE'),gate=last(GATES,'MEAN'),horizon=last(HORIZONS,'ALL'))
def getdata():
 l=read(D/'DATA_LOCK.json');assert sha(RUN/'HISTORICAL.jsonl.gz')==l['historical']
 rows=list(lines(RUN/'HISTORICAL.jsonl.gz'));f=read(RUN/'FILL_LOCK.json');assert f==read(D/'FILL_LOCK.json')
 m={}
 for z in f['files']:
  assert sha(RUN/z['file'])==z['sha256']
  for x in lines(RUN/z['file']):
   assert x['index'] not in m;m[x['index']]=x
 # Hash per file again once; dictionary keys are unique by construction.
 assert len(m)==l['missing_prior']
 for i,x in enumerate(rows):
  a=str(x['prior'])
  if a not in x['labels']:
   z=m.pop(i);assert z['seed']==x['seed'] and z['move']==x['prior'];x['labels'][a]=z['label']
  assert set(map(str,pool(x,4)))<=set(x['labels'])
 assert not m
 g={}
 for sp in ('RETAINED','HIST','TRAIN','TEST'):
  for ep in locked(P92,sp):
   for x in ep['roots']:
    key=(x['seed'],tuple(x['history']),x['color']);v=x['choices']['GEOM'];assert key not in g or g[key]==v;g[key]=v
 for x in rows:
  x['geom']=g[(x['seed'],tuple(x['history']),x['color'])]
  assert x['geom']['a']==x['readouts'][str(x['geom']['k'])]
 return rows
def u(r,k,a):
 z=val(r,a);return float(z[0]-PRICE*(z[1]+r['stages'][str(k)]['physical']))
def family_means(rows,out):
 f=C.defaultdict(list)
 for r,z in zip(rows,out):f[r['family']].append(z)
 return {k:statistics.mean(v) for k,v in f.items()}
def cv_job(args):
 name,g,rows=args;sp=compile_genes(g);out={};occ=C.Counter();call=0
 for fold in folds(rows):
  t=[r for r in rows if r['family'] not in fold];v=[r for r in rows if r['family'] in fold];m=fit_model(t,sp)
  assert set(r['family'] for r in t).isdisjoint(fold)
  res=[offline(m,r) for r in v]
  for a in res:occ[str(a['k'])]+=1
  f=family_means(v,[a['u'] for a in res]);assert not set(out)&set(f);out.update(f);call+=sum(a['calls'] for a in res)
 return name,dict(genes=g,spec=sp,net=statistics.mean(out.values()),family=out,horizons=dict(occ),calls=call)
def credit(results):
 fam=sorted(next(iter(results.values()))['family']);out={}
 for t in mh.TOKENS:
  yes=[a for a,x in results.items() if t in x['spec'].values()];no=[a for a in results if a not in yes]
  if not yes or not no:continue
  z=[statistics.mean(results[a]['family'][f] for a in yes)-statistics.mean(results[a]['family'][f] for a in no) for f in fam]
  out[t]=dict(mean=statistics.mean(z),families=len(z),yes=yes,no=no)
 return out
def rapfi_model():
 z=read(RUN/'RAPFI_DEV.json');cnt=C.Counter(r['family'] for r in z)
 rows=[(r['features'],r['delta'],1/cnt[r['family']]) for r in z]
 m=fit(rows)
 # Small paired sample: estimate joint net, but use conservative posterior mean bound.
 return dict(model=m,price=.002,gate='NET_LCB',n=len(z),changed=sum(not r['same'] for r in z),families=len(cnt))
def main():
 rows=getdata();print('DATA',len(rows),len({r['family'] for r in rows}),flush=True)
 s=read(D/'MATHHARNESS95.json');assert s['history'][-1]['stage']=='C03'
 names={f'O{i:02}':g for i,g in enumerate(BASE)}
 with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as ex:res=dict(ex.map(cv_job,[(a,g,rows) for a,g in names.items()]))
 print('BASE_CV',[(k,round(v['net'],6),v['horizons']) for k,v in res.items()],flush=True)
 # Recompute within-stage credit on the full set after mutation, not independent
 # repeated assimilation of the same validation families.
 prior=copy.deepcopy(s);temp=copy.deepcopy(s);mh.update(temp,'C04-provisional-base',credit(res))
 bank=mh.bank(temp);tokens=[t for t,n in bank.items() for _ in range(n)];assert len(tokens)==16384
 fam=sorted(next(iter(res.values()))['family']);pop=list(names.values());sc={i:[res[a]['family'][f] for f in fam] for i,a in enumerate(names)}
 rng=random.Random(202611309505);seen={tuple(x['spec'].values()) for x in res.values()};children=[]
 for parent in sorted(names,key=lambda a:(res[a]['net'],a))[:4]:
  for it in range(1,10001):
   partner=_lexicase(pop,sc,rng);g=_mutate(_cross(names[parent],partner,rng,5),rng,tokens,5);sp=compile_genes(g);key=tuple(sp.values())
   keep=set(sp.values())&set(res[parent]['spec'].values())&set(g)&set(names[parent])
   if key not in seen and keep:
    a=f'M{len(children)}';seen.add(key);children.append(dict(id=a,parent=parent,partner=next(k for k,v in names.items() if v==partner),genes=g,inherited=sorted(keep),attempt=it));break
  else:raise RuntimeError('mutation exhausted')
 with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as ex:res.update(dict(ex.map(cv_job,[(z['id'],z['genes'],rows) for z in children])))
 controls={a:family_means(rows,[u(r,0,r['prior']) if a=='SAFE_PRIOR0' else u(r,r['geom']['k'],r['geom']['a']) for r in rows]) for a in ('SAFE_PRIOR0','COMPACT_GEOM')}
 best=max(res,key=lambda a:(res[a]['net'],a));m=fit_model(rows,res[best]['spec'])
 print('CHILDREN',children,flush=True);print('FINAL_CV',[(k,round(v['net'],6),v['horizons']) for k,v in res.items()],'controls',[(k,statistics.mean(v.values())) for k,v in controls.items()],'best',best,flush=True)
 eid='C04_nested_family_cv:'+sha(D/'FILL_LOCK.json')+':'+sha(Path(__file__))
 mh.update(prior,eid,credit(res));mh.stage(prior,'C04','actual weighted base+child OOF contrast replaces provisional base credit; frozen before arena')
 mh.write(D/'MATHHARNESS95.json',prior)
 dump(D/'FIT95.json',dict(source=sha(Path(__file__)),data_lock=sha(D/'DATA_LOCK.json'),fill_lock=sha(D/'FILL_LOCK.json'),cv=res,controls=controls,mutation_bank=bank,mutation_provisional=temp['evidence'][-1],children=children,selected=best,final_bank=prior['bank'],rapfi=rapfi_model()))
 dump(D/'MODEL95.json',dict(selected=best,nn=m,rapfi=rapfi_model(),fit=sha(D/'FIT95.json'),options=sha(D/'options95.py'),plan=sha(D/'PLAN95.json'),mathharness=sha(D/'MATHHARNESS95.json')))
if __name__=='__main__':main()
