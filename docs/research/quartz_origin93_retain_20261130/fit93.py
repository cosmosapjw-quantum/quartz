from paths93 import *
from collect93 import locked
from policy93 import *
from policy83 import fit as jointfit
from ga_ops89 import _lexicase,_cross,_mutate
import collections as C,json,random,math
TOKENS=['CORE','FISH','JOINT','GAUSS','CAT','RISK','LABEL_G','LABEL_T','TRANSFER','LOCAL']
BASE=[['CORE','GAUSS','LABEL_G','TRANSFER'],['FISH','GAUSS','LABEL_G','TRANSFER'],['JOINT','GAUSS','LABEL_G','TRANSFER'],['CORE','CAT','LABEL_G','TRANSFER'],['JOINT','CAT','LABEL_T','TRANSFER'],['JOINT','RISK','LABEL_G','TRANSFER'],['CORE','CAT','LABEL_G','LOCAL']]
def compile93(g):
 s=dict(features='CORE',kind='GAUSS',label='GEOM',transfer=True)
 for t in g:
  assert t in TOKENS
  if t in ('CORE','FISH','JOINT'):s['features']=t
  elif t in ('GAUSS','CAT','RISK'):s['kind']=t
  elif t in ('LABEL_G','LABEL_T'):s['label']='GEOM' if t=='LABEL_G' else 'FULL_G'
  else:s['transfer']=t=='TRANSFER'
 return s
def prior_rows():
 out=[]
 for sp in ('RETAINED','HIST','TRAIN','TEST'):
  for e in locked(P92,sp):
   for r in e['roots']:
    for k in (1,2):
     rd=r['readouts'][str(k)];a,b=rd['a'],rd['prev']
     if a==b:continue
     s=r['stages'][str(k)];cs=r['cont'];v={}
     for mode in ('GEOM','FULL_G'):
      c,p=cs[str(a)][mode],cs[str(b)][mode];v[mode]=[p['payoff']-c['payoff'],p['own_nn']-c['own_nn']]
     out.append(dict(family=r['family'],stage=k,x=features(s,r['seed'],a,b),z=v,source='PRIOR',seed=r['seed'],geometry=r['geometry']))
 return out
def actual(sp):
 out=[]
 for e in locked(T,sp):
  for r in e['pairs']:out.append(dict(family=r['family'],stage=r['stage'],x=features(r['snapshot'],r['seed'],r['current'],r['previous']),z=r['delta'],source=sp,seed=r['seed'],geometry=e['job']['geometry']))
 return out
def fit(rs,sp):
 rr=[r for r in rs if sp['transfer'] or r['source']!='PRIOR'];out={}
 for k in (1,2):
  z=[r for r in rr if r['stage']==k];ct=C.Counter((r['family'],r['source']) for r in z)
  if not z:continue
  wt=lambda r:(.5 if r['source']=='PRIOR' else 1.)/ct[r['family'],r['source']]
  if sp['kind']=='GAUSS':out[str(k)]=jointfit([([r['x'][i] for i in ids(sp)],r['z'][sp['label']],wt(r)) for r in z],['RET93'])
  else:
   glob=empty();cells={}
   for r in z:
    d,c=r['z'][sp['label']];w=wt(r);add(glob,d,c,w);add(cells.setdefault(cell(r['x'],sp),empty()),d,c,w)
   out[str(k)]=dict(global_=glob,cells=cells)
   out[str(k)]['global']=out[str(k)].pop('global_')
 return dict(spec=sp,model=out)
def assess(g,rs):
 z=C.defaultdict(list);n=0
 for r in rs:
  d,c=r['z']['GEOM'];use=gain(g,r['x'],r['stage'])>0;n+=int(use);z[r['family']].append((d-PRICE*c)*use)
 return dict(net=sum(sum(v)/len(v) for v in z.values())/max(1,len(z)),n=len(rs),families=len(z),retain=n)
def main():
 pr=prior_rows();hi=actual('HIST');tr=actual('TRAIN');rs=pr+hi+tr
 # Sparse actual fresh TRAIN; family-blocked CV on the complete occupied development set.
 fam=sorted({r['family'] for r in hi+tr});assert len(fam)>=3
 def cv(sp):
  vals=[];cases=[]
  for i in range(3):
   f=set(fam[i::3]);g=fit([r for r in rs if r['family'] not in f],sp);v=[r for r in hi+tr if r['family'] in f];vals.append(assess(g,v))
   cases.extend(round(1e6*assess(g,[r for r in v if r['stage']==k])['net']) for k in (1,2))
  return sum(v['net']*v['families'] for v in vals)/sum(v['families'] for v in vals),cases,vals
 genes={f'R{i:02}':g for i,g in enumerate(BASE)};scores={a:cv(compile93(g)) for a,g in genes.items()}
 old=read(P92/'CANDIDATES92.json');w0=old['weights'];native=old['native_credit']['weights'];prior=dict(CORE=w0['CORE']['multiplicity'],FISH=w0['FISH']['multiplicity'],JOINT=w0['JOINT']['multiplicity'],TRANSFER=w0['RETAIN']['multiplicity'],LOCAL=w0['DROP']['multiplicity'])
 weights={}
 for t in TOKENS:
  a=[scores[k][0] for k,g in genes.items() if t in g];b=[scores[k][0] for k,g in genes.items() if t not in g];v=sum(a)/len(a)-sum(b)/len(b) if a and b else 0.;p=prior.get(t,8);weights[t]=dict(prior=p,credit=v,multiplicity=max(1,min(48,round(p*math.exp(max(-1,min(1,v/.05)))))))
 pop=list(genes.values());sc={i:scores[a][1] for i,a in enumerate(genes)};ident={tuple(g):a for a,g in genes.items()};used={json.dumps(compile93(g),sort_keys=True) for g in pop};bank=[t for t,v in weights.items() for _ in range(v['multiplicity'])];rng=random.Random(202611309303);children=[]
 for a in sorted(genes,key=lambda a:(scores[a][0],a))[:3]:
  for it in range(1,3001):
   p=_lexicase(pop,sc,rng);g=_mutate(_cross(genes[a],p,rng,6),rng,bank,6);key=json.dumps(compile93(g),sort_keys=True)
   if key not in used and set(g)&set(genes[a]):
    n=f'RX{len(children)}';genes[n]=g;scores[n]=cv(compile93(g));used.add(key);children.append(dict(id=n,parents=[a,ident[tuple(p)]],genes=g,attempt=it));break
  else:raise RuntimeError(a)
 cand={a:dict(fit(rs,compile93(g)),genes=g) for a,g in genes.items()}
 arms=['COMPACT_GEOM','COMPACT_T','KX5','SX1','SX2','S04','DYN_SX1','REG_SX1','DYN_SX2','REG_SX2','NORETAIN','ALWAYS',*cand]
 z=dict(candidates=cand,arms=arms,cv={a:dict(net=v[0],cases=v[1],folds=v[2]) for a,v in scores.items()},weights=weights,children=children,counts=dict(prior=len(pr),hist=len(hi),train=len(tr),actual_families=len(fam)),locks={sp:sha(T/f'{sp}_LOCK.json') for sp in ('HIST','TRAIN')},old=sha(P92/'CANDIDATES92.json'),plan=sha(D/'PLAN93.json'),policy=sha(D/'policy93.py'),fit=sha(D/'fit93.py'),scope='actual occupied changed-stop CV, older counterfactual stage prior fractional half family mass, complete CAL games selection; no root-only promotion')
 (D/'CANDIDATES93.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('FIT93',z['counts'],children,'weights',weights,flush=True)
 for a,v in scores.items():print(a,genes[a],v[0],flush=True)
if __name__=='__main__':main()
