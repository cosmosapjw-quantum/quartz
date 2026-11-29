from paths83 import D,T,read,sha
from data83 import labels,historical,unique
from policy83 import train,compile_genes,choose_action,buy,fit_buy,key,predict,vector,TOKENS,GROUPS
from ga_ops83 import _lexicase,_cross,_mutate
import collections as C,random,json,math,itertools,numpy as np
PRICE=.01
BASE=[
 ['UNION','INFO','GEOMETRY','SEED','MEAN','FREE'],
 ['UNION','INFO','GEOMETRY','SEED','LCB','FREE'],
 ['UNION','INFO','GEOMETRY','SEED','SAFE','FREE'],
 ['VISIT','INFO','MEAN','FREE'],
 ['PRIOR','GEOMETRY','MEAN','FREE'],
 ['GEOMPOOL','GEOMETRY','SAFE','FREE'],
 ['UNION','MEAN','FREE'],
 ['UNION','INFO','GEOMETRY','SEED','MEAN','PAID'],
 ['UNION','INFO','GEOMETRY','SEED','LCB','PAID'],
 ['UNION','INFO','GEOMETRY','SEED','MEAN','ADAPT'],
 ['VISIT','INFO','SAFE','ADAPT'],
 ['PRIOR','SEED','LCB','ADAPT'],
]
def value(r,a,paid):
 z=r['labels'][str(a)] if a!=r['anchor'] else dict(z=[0,0],sensitivity=[0,0])
 c=r['paid_extra'] if paid else 0
 d,f=z['z'];return dict(chosen=a,paid=paid,d=d,f=f,root=c,net=d-PRICE*(f+c),sensitivity=z['sensitivity'][0]-PRICE*(z['sensitivity'][1]+c))
def choose(model,r,spec,paid):
 st=int(paid);pre=r['post' if paid else 'pre'];a=choose_action(model,pre,r['base'],r['seed'],st,spec,PRICE)
 return value(r,a,paid)
def fold(r,k):return int(r['family'].split(':')[-1])%k
class Fitter:
 def __init__(self,rows):
  self.rows=rows;self.cache={};self.acq={}
 def model(self,rows,groups):
  k=(tuple(groups),tuple(sorted({r['family'] for r in rows})))
  if k not in self.cache:self.cache[k]=train(unique(rows)[0],groups)
  return self.cache[k]
 def buyfit(self,rows,spec,k=3):
  # Out-of-fold action readout observations. Families never split.
  ck=(key(spec['groups']),spec['pool'],spec['gate'],tuple(sorted({r['family'] for r in rows})),k)
  if ck in self.acq:return self.acq[ck]
  yy=[];rs=[]
  for i in range(k):
   tr=[r for r in rows if fold(r,k)!=i];te=[r for r in rows if fold(r,k)==i]
   if not te:continue
   assert tr
   m=self.model(tr,spec['groups'])
   for r in te:
    yy.append(choose(m,r,spec,True)['net']-choose(m,r,spec,False)['net']);rs.append(r)
  assert len(rs)==len(rows)
  v=fit_buy(rs,yy);self.acq[ck]=v;return v
 def build(self,rows,spec,k=3):
  m=dict(self.model(rows,spec['groups']))
  if spec['buy']=='ADAPT':m['acquire']=self.buyfit(rows,spec,k)
  return m
 def predict(self,m,r,spec):
  return choose(m,r,spec,buy(m,r['pre'],r['base'],r['seed'],spec))
 def cv(self,spec):
  out=[]
  for i in range(3):
   tr=[r for r in self.rows if fold(r,3)!=i];te=[r for r in self.rows if fold(r,3)==i]
   if not te:continue
   # Inner split is independently reassigned by quotient of outer family ID.
   # For acquisition, use leave-one-family-group-out among outer train.
   m=dict(self.model(tr,spec['groups']))
   if spec['buy']=='ADAPT':
    xx=[];yy=[]
    for j in (0,1):
     u=[r for r in tr if (int(r['family'].split(':')[-1])//3)%2!=j];v=[r for r in tr if (int(r['family'].split(':')[-1])//3)%2==j]
     if not v:continue
     assert u
     mm=self.model(u,spec['groups'])
     for r in v:xx.append(r);yy.append(choose(mm,r,spec,True)['net']-choose(mm,r,spec,False)['net'])
    assert len(xx)==len(tr);m['acquire']=fit_buy(xx,yy)
   for r in te:out.append((r,self.predict(m,r,spec)))
  assert len(out)==len(self.rows)
  return out
def mean_family(vals):
 groups=C.defaultdict(list)
 for r,v in vals:groups[r['family']].append(v)
 return sum(sum(v)/len(v) for v in groups.values())/len(groups) if groups else 0.
def metrics(rs,results):
 n=len(rs);assert n==len(results)>0
 out={k:sum(x[k] for x in results)/n for k in ('d','f','root','net','sensitivity')}
 out.update(n=n,physical_nn=sum(r['root_nn']+x['root'] for r,x in zip(rs,results))/n,paid=sum(x['paid'] for x in results),changed=sum(x['chosen']!=r['anchor'] for r,x in zip(rs,results)),positive=sum(x['d']>0 for x in results),negative=sum(x['d']<0 for x in results))
 return out
def cases(cv,p):
 return [round(1e6*mean_family((r,v['net']) for r,v in cv if r['seed']==s and r['geometry']==g)) for s in p['seeds'] for g in ('central','whole')]
def fixed_results(rs,a):
 out=[]
 for r in rs:
  m,c=r['programs'][a];x=value(r,m,False);x['root']=c-r['root_nn'];x['paid']=x['root']>0;x['net']=x['d']-PRICE*(x['f']+x['root']);x['sensitivity']-=PRICE*x['root'];out.append(x)
 return out
def canon(g):return json.dumps(compile_genes(g),sort_keys=True)
def fit_all(tr,ca,hist,p,ga):
 assert all(r['regime']=='HISTORY82' for r in tr+ca) and all(r['regime']=='STATELESS' for r in hist)
 f=Fitter(tr);history_model=train(hist,list(GROUPS))
 cv={};gens={f'G{i:02}':g for i,g in enumerate(BASE)}
 for a,g in gens.items():cv[a]=f.cv(compile_genes(g))
 # Historical native credits initialize grammar-token prior. TRAIN OOF fitness updates it.
 w=ga['weights'];prior={'INFO':round((w['FISH']['multiplicity']+w['SUSC']['multiplicity']+w['JSD']['multiplicity'])/3),'GEOMETRY':w['GEOM']['multiplicity'],'SAFE':w['RETAIN']['multiplicity'],'LCB':w['RETAIN']['multiplicity'],'VISIT':w['VOTE']['multiplicity'],'PRIOR':w['PRIOR']['multiplicity'],'GEOMPOOL':w['GEOM']['multiplicity'],'UNION':8,'SEED':8,'MEAN':8,'FREE':8,'PAID':8,'ADAPT':8}
 # Program marginal credit on actual nested OOF TRAIN trajectories, not TEST.
 weights={}
 for t in TOKENS:
  u=[mean_family((r,v['net']) for r,v in cv[a]) for a,g in gens.items() if t in g]
  v=[mean_family((r,x['net']) for r,x in cv[a]) for a,g in gens.items() if t not in g]
  diff=(sum(u)/len(u)-sum(v)/len(v)) if u and v else 0.
  mult=max(1,min(48,round(prior[t]*math.exp(max(-1,min(1,diff/.05))))))
  weights[t]=dict(prior=prior[t],credit=diff,multiplicity=mult)
 pool=[t for t in TOKENS for _ in range(weights[t]['multiplicity'])]
 pop=list(gens.values());scores={i:cases(cv[a],p) for i,a in enumerate(gens)};ids={tuple(g):a for a,g in gens.items()};used={canon(g) for g in pop};rng=random.Random(202611298301)
 children=[]
 weak=sorted(gens,key=lambda a:(sum(cases(cv[a],p)),a))[:6]
 for a in weak:
  g=gens[a]
  for it in range(1,2001):
   partner=_lexicase(pop,scores,rng);child=_mutate(_cross(g,partner,rng,7),rng,pool,7)
   if canon(child) not in used and set(child)&set(g):
    name=f'E{len(children):02}';used.add(canon(child));gens[name]=child;cv[name]=f.cv(compile_genes(child));children.append(dict(id=name,parents=[a,ids[tuple(partner)]],genes=child,attempt=it));break
  else:raise RuntimeError(a)
 fits={};cal_metrics={};train_metrics={}
 for a,g in gens.items():
  spec=compile_genes(g);m=f.build(tr,spec);fits[a]=dict(spec=spec,model=m,genes=g)
  cal_metrics[a]=metrics(ca,[f.predict(m,r,spec) for r in ca])
  z=cv[a];train_metrics[a]=metrics([r for r,v in z],[v for r,v in z])
 limit=metrics(ca,fixed_results(ca,'U8'))['physical_nn']
 feasible=[a for a,x in cal_metrics.items() if x['d']>=0 and x['physical_nn']<=limit+1e-12 and x['net']>0]
 selected=max(feasible,key=lambda a:(cal_metrics[a]['net'],-cal_metrics[a]['physical_nn'],a)) if feasible else 'C0'
 def best(names):return max(names,key=lambda a:(cal_metrics[a]['net'],-cal_metrics[a]['physical_nn'],a))
 free_best=best([a for a,v in fits.items() if v['spec']['buy']=='FREE'])
 adapt_best=best([a for a,v in fits.items() if v['spec']['buy']=='ADAPT'])
 evolved=max([a['id'] for a in children],key=lambda a:(train_metrics[a]['net'],a))
 native_best=max([a for a in p['arms'] if a.startswith('M83_')],key=lambda a:(metrics(tr,fixed_results(tr,a))['net'],a))
 aliases={'SELECT':selected,'FREE_ALL':'G00','PAID_ALL':'G07','ADAPT_ALL':'G09','FREE_CAL':free_best,'ADAPT_CAL':adapt_best,'EVOLVED':evolved}
 arena=['C0','U8','M81_5',native_best,'P_Q',*aliases]
 return dict(history_model=history_model,grammars=fits,grammar_weights=weights,grammar_children=children,grammar_cv_cases={a:cases(z,p) for a,z in cv.items()},cv=train_metrics,cal=cal_metrics,selected=selected,aliases=aliases,native_best=native_best,limit=limit,arena_arms=arena,train_n=len(tr),cal_n=len(ca),history_n=len(hist),price=PRICE)
def main():
 p=read(D/'PLAN83.json');ga=read(D/'GA83.json');tr=labels('TRAIN');ca=labels('CAL');hist=historical()
 z=fit_all(tr,ca,hist,p,ga)
 z.update(plan=sha(D/'PLAN83.json'),history=sha(D/'HIST83.json.gz'),train_lock=sha(T/'TRAIN_LOCK.json'),cal_lock=sha(T/'CAL_LOCK.json'),fit=sha(D/'fit83.py'),policy=sha(D/'policy83.py'),bridge=sha(D/'bridge83.py'))
 (D/'MODEL83.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('FIT',z['train_n'],z['cal_n'],'HIST',z['history_n'],'selected',z['selected'],'aliases',z['aliases'],'native',z['native_best'],'U8 ceiling',z['limit'],flush=True)
 print('GRAMMAR_WEIGHTS',z['grammar_weights'],'CHILDREN',z['grammar_children'],flush=True)
 for a,x in z['grammars'].items():print(a,x['genes'],'OOF',z['cv'][a],'CAL',z['cal'][a],flush=True)
if __name__=='__main__':main()
