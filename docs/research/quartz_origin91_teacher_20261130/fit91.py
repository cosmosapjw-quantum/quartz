"""Train-only family-wise evidence, two occupancy domains, whole-game CAL selects later."""
from paths91 import *
from common91 import setup
from policy91 import record,fit,decide,metrics,posterior
from ga_ops89 import _lexicase,_cross,_mutate
import gzip,json,math,random,collections as C
TOKENS=['GEO','INFO','JOINT','ADD','PRUNE','ALL','G','DUAL','POST','PRIOR','RISK']
BASE=[['GEO','PRUNE','PRIOR','DUAL'],['INFO','PRUNE','PRIOR','DUAL'],['JOINT','PRUNE','PRIOR','DUAL'],['ADD','PRUNE','PRIOR','DUAL'],['JOINT','ALL','PRIOR','DUAL'],['JOINT','ALL','POST','DUAL'],['JOINT','PRUNE','PRIOR','G'],['JOINT','ALL','PRIOR','DUAL','RISK']]
def compile91(g):
 s=dict(cell='JOINT',scope='PRUNE',domain='DUAL',prior=4.,risk=False)
 for t in g:
  assert t in TOKENS
  if t in ('GEO','INFO','JOINT','ADD'):s['cell']=t
  elif t in ('PRUNE','ALL'):s['scope']=t
  elif t in ('G','DUAL'):s['domain']=t
  elif t in ('POST','PRIOR'):s['prior']=0. if t=='POST' else 4.
  else:s['risk']=True
 return s
def read_new(split):
 l=read(T/f'{split}_LOCK.json');assert l['plan']==sha(D/'PLAN91.json') and l['ga']==sha(D/'GA91.json') and l['runner']==sha(D/'collect91.py') and l['binary']==sha(T/'mcts_demo')
 for f in l['files']:
  p=T/f['file'];assert sha(p)==f['sha256']
  yield from map(json.loads,gzip.open(p,'rt'))
def training():
 ctx=setup();allrows=[];epmeta={};locks={}
 for sp in ('TRAIN','CAL','TEST'):
  l=read(P90/f'{sp}_LOCK.json');locks['old90_'+sp]=sha(P90/f'{sp}_LOCK.json')
  for f in l['files']:
   p=P90/f['file'];assert sha(p)==f['sha256']
   for e in map(json.loads,gzip.open(p,'rt')):
    key='90/'+str(e['job']['id'])+'/'+str(e['seed'])+'/'+str(e['color'])
    epmeta[key]=dict(family=json.dumps(e['job']['family'],separators=(',',':')),seed=e['seed'],geometry=e['job']['geometry'],source='OLD90')
    for r in e['roots']:
     r=dict(r,episode=key,occ=['G'],source='OLD90',geometry=e['job']['geometry'],contrasts={mode:{a:[z['d'],z['n']] for a,z in vals.items()} for mode,vals in r['contrasts'].items()})
     allrows.append(record(r,ctx))
 for sp in ('HIST','TRAIN'):
  locks[sp]=sha(T/f'{sp}_LOCK.json')
  for e in read_new(sp):
   key=sp+'/'+str(e['job']['id'])+'/'+str(e['seed'])+'/'+str(e['color'])
   assert key not in epmeta
   epmeta[key]=dict(family=json.dumps(e['job']['family'],separators=(',',':')),seed=e['seed'],geometry=e['job']['geometry'],source=sp)
   for r in e['roots']:
    allrows.append(record(dict(r,episode=key),ctx))
 assert all(r['family']==epmeta[r['episode']]['family'] for r in allrows)
 return allrows,epmeta,locks
def estimate(g,rs,epmeta):
 # G occupancy + T continuation surrogate, not repeated candidate's complete-game value.
 sums={k:[0,0] for k in epmeta};acts=C.Counter()
 for r in rs:
  if 'G' not in r['occ'] or r['episode'] not in sums:continue
  name,_=decide(g,r['f']);acts[name]+=1
  if name!='GEOM':
   z=r['z']['FULL_G'][name];sums[r['episode']][0]+=z[0];sums[r['episode']][1]+=z[1]
 out=metrics([(epmeta[k]['family'],*v) for k,v in sums.items()]);out['actions']=dict(acts)
 return out
def main():
 rows,eps,locks=training();tr=[r for r in rows if r['source']=='TRAIN'];hist=[r for r in rows if r['source']!='TRAIN']
 families=sorted({e['family'] for e in eps.values() if e['source']=='TRAIN'})
 assert len(families)==24 and not set(families)&{r['family'] for r in hist}
 p=read(D/'PLAN91.json');cache={}
 def cv(sp):
  key=json.dumps(sp,sort_keys=True)
  if key in cache:return cache[key]
  out=[];cases=C.defaultdict(list)
  for i in range(3):
   fs=set(families[i::3]);model=fit(hist+[r for r in tr if r['family'] not in fs]);v=[r for r in tr if r['family'] in fs];e={k:x for k,x in eps.items() if x['source']=='TRAIN' and x['family'] in fs};g=dict(spec=sp,model=model)
   q=estimate(g,v,e);out.append(q)
   for seed in p['seeds']:
    for geo in ('central','whole'):
     ee={k:x for k,x in e.items() if x['seed']==seed and x['geometry']==geo}
     cases[seed,geo].append(estimate(g,v,ee)['net'])
  v=[round(1e6*sum(cases[s,g])/3) for s in p['seeds'] for g in ('central','whole')]
  cache[key]=(sum(q['net'] for q in out)/3,v,out);return cache[key]
 genes={f'H{i:02}':g for i,g in enumerate(BASE)};scores={a:cv(compile91(g)) for a,g in genes.items()}
 # Existing rescue grammar credit is prior; new family OOF evidence changes proposal weights.
 old=read(P90/'MODEL90.json')['weights'];oldmap={'PRIOR':'MEAN','POST':'MEAN','PRUNE':'FULL','ALL':'NEXT','G':'GEO','DUAL':'JOINT','RISK':'CANTELLI'}
 weights={}
 for token in TOKENS:
  w0=old.get(oldmap.get(token,token),{}).get('multiplicity',8)
  yes=[scores[a][0] for a,g in genes.items() if token in g];no=[scores[a][0] for a,g in genes.items() if token not in g]
  cr=sum(yes)/len(yes)-sum(no)/len(no) if yes and no else 0.
  weights[token]=dict(prior=w0,credit=cr,multiplicity=max(1,min(48,round(w0*math.exp(max(-1,min(1,cr/.05)))))))
 pop=list(genes.values());scores0={i:scores[a][1] for i,a in enumerate(genes)};ids={tuple(g):a for a,g in genes.items()}
 bank=[t for t,v in weights.items() for _ in range(v['multiplicity'])];used={json.dumps(compile91(g),sort_keys=True) for g in pop};rng=random.Random(202611309102);kids=[]
 for a in sorted(genes,key=lambda a:(scores[a][0],a))[:3]:
  for it in range(1,3001):
   partner=_lexicase(pop,scores0,rng);g=_mutate(_cross(genes[a],partner,rng,6),rng,bank,6);k=json.dumps(compile91(g),sort_keys=True)
   if k not in used and set(g)&set(genes[a]):
    n=f'HX{len(kids)}';genes[n]=g;scores[n]=cv(compile91(g));used.add(k);kids.append(dict(id=n,parents=[a,ids[tuple(partner)]],genes=g,attempt=it));break
  else:raise RuntimeError(a)
 model=fit(rows);candidates={a:dict(spec=compile91(g),model=model,genes=g) for a,g in genes.items()}
 # Retrospective label acquisition, ranks from historical-only model and TRAIN features, no TRAIN target in ordering.
 # Compare equal family count (12/24); report actual retained collection costs, not equal cost.
 prior=fit(hist);acq={}
 for strategy in ('FIRST','ENTROPY','EPI'):
  def rank(f):
   rr=[r for r in tr if r['family']==f and 'G' in r['occ']]
   if strategy=='FIRST' or not rr:return 0.
   if strategy=='ENTROPY':return sum(r['f']['desc'][5] for r in rr)/len(rr)
   zz=[posterior(prior,r['f'],'FULL','INFO','G') for r in rr]
   return sum(z['event_var']/(z['A']+1) for z in zz)/len(zz)
  chosen=sorted(families,key=lambda f:(-rank(f),f))[:12];ss=[r for r in tr if r['family'] in chosen]
  a='ACQ_'+strategy;candidates[a]=dict(spec=compile91(['JOINT','PRUNE','PRIOR','DUAL']),model=fit(hist+ss),genes=['JOINT','PRUNE','PRIOR','DUAL'])
  acq[a]=dict(families=chosen,roots=len(ss),calls=sum(r['cost'] for r in ss),scope='retained labels; ranking uses historical-only posterior and fresh prefix observations; matched family count, not equal physical cost')
 native={}
 for a in read(D/'GA91.json')['children']:
  name=a['id'];ss={k:[0,0] for k,e in eps.items() if e['source']=='TRAIN'}
  for r in tr:
   if 'G' in r['occ']:
    z=r['z']['FULL_G'][name];ss[r['episode']][0]+=z[0];ss[r['episode']][1]+=z[1]
  native[name]=metrics([(eps[k]['family'],*v) for k,v in ss.items()])
 best=max(native,key=lambda a:(native[a]['net'],a));evolved=max(kids,key=lambda x:scores[x['id']][0])['id']
 arms=['COMPACT_GEOM','FULL_G','NATIVE_T','COMPACT_T','KX5',best,*genes,*acq]
 out=dict(candidates=candidates,cv={a:dict(net=v[0],cases=v[1],folds=v[2]) for a,v in scores.items()},weights=weights,children=kids,acquisition=acq,native=native,native_best=best,evolved=evolved,cal_arms=arms,
  rows=dict(C.Counter(r['source'] for r in rows)),families=len(set(r['family'] for r in rows)),episodes=len(eps),locks=locks,plan=sha(D/'PLAN91.json'),ga=sha(D/'GA91.json'),binary=sha(T/'mcts_demo'),fit=sha(D/'fit91.py'),policy=sha(D/'policy91.py'),source_scope='old90 typed G-only, HIST G/T, TRAIN G/T; reference FULL_G labels; separate occupancy counts; actual CAL selection later')
 (D/'CANDIDATES91.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('FIT91',out['rows'],'families',out['families'],'episodes',len(eps),'native',native,'children',kids,'acq',acq,'cal',len(arms),flush=True)
 for a,v in out['cv'].items():print(a,genes[a],v['net'],v['cases'],flush=True)
if __name__=='__main__':main()
