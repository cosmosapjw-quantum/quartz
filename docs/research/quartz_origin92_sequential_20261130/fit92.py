"""Family-blocked nested fitted continuation policies on actual stage labels.
No per-root clairvoyant max enters target construction."""
from paths92 import *
from common92 import setup
from policy92 import *
from policy83 import fit as jointfit
from ga_ops89 import _lexicase,_cross,_mutate
import numpy as np
import gzip,json,collections as C,random,math
TOKENS=('CORE','FISH','JOINT','RETAIN','DROP','TEACHER','LEARN','MYOPIC','BACKWARD','G','UNION','LABEL_G','LABEL_T')
BASE=[
 ['CORE','TEACHER','BACKWARD','UNION','LABEL_T'],
 ['FISH','TEACHER','BACKWARD','UNION','LABEL_T'],
 ['JOINT','TEACHER','BACKWARD','UNION','LABEL_T'],
 ['JOINT','TEACHER','BACKWARD','UNION','LABEL_T','RETAIN'],
 ['JOINT','TEACHER','MYOPIC','UNION','LABEL_T','RETAIN'],
 ['JOINT','LEARN','BACKWARD','UNION','LABEL_T','RETAIN'],
 ['FISH','LEARN','BACKWARD','UNION','LABEL_G','RETAIN'],
 ['JOINT','TEACHER','BACKWARD','G','LABEL_T','RETAIN'],
 ['CORE','TEACHER','MYOPIC','UNION','LABEL_T','DROP'],
 ['JOINT','TEACHER','BACKWARD','UNION','LABEL_G','RETAIN']]
def compile92(genes):
 s=dict(features='CORE',init='TEACHER',depth='BACKWARD',domain='UNION',label='FULL_G',retain=False)
 for t in genes:
  assert t in TOKENS
  if t in ('CORE','FISH','JOINT'):s['features']=t
  elif t in ('TEACHER','LEARN'):s['init']=t
  elif t in ('MYOPIC','BACKWARD'):s['depth']=t
  elif t in ('G','UNION'):s['domain']=t
  elif t in ('LABEL_G','LABEL_T'):s['label']='GEOM' if t=='LABEL_G' else 'FULL_G'
  else:s['retain']=t=='RETAIN'
 return s
def ids(sp):
 a=[0,1,2,3,4,5,11,12,13,14,15,19]
 if sp['features']!='CORE':a+=[6,7,8,9,10,16]
 if sp['features']=='JOINT':a+=[17,18]
 return sorted(a)
def zero(sp):return dict(spec=sp,buy=[[0.]*N for _ in EARLY],retain=[[0.]*N for _ in EARLY],details={})
def fitcoef(rs,k,zs,sp):
 a=ids(sp);ct=C.Counter(r['family'] for r in rs)
 if not rs:return [0.]*N,dict(n=0,families=0)
 m=jointfit([([r['x'][str(k)][i] for i in a],z,1/ct[r['family']]) for r,z in zip(rs,zs)],['SEQ92'])
 w=[0.]*N
 for i,(y,c) in zip(a,m['M']):w[i]=y-.16*c
 return w,m
def folds(rs):
 fam=sorted({r['family'] for r in rs})
 assert len(fam)>=3
 for i in range(3):
  f=set(fam[i::3]);yield [r for r in rs if r['family'] not in f],[r for r in rs if r['family'] in f]
def build(rs,sp,min_k=0):
 # Caller applies occupancy filter once. Nested folds only use their own complement.
 g=zero(sp);mode=sp['label']
 for k in reversed([x for x in EARLY if x>=min_k]):
  q=STAGES[STAGES.index(k)+1]
  rtargets=[];buyrows=[]
  for r in rs:
   rd=r['rd'][str(k)];a=rd['a'];prev=rd['prev']
   if sp['retain'] and prev is not None and prev!=a:
    rtargets.append((r,diff(r,k,a,k,prev,mode)))
  w,det=fitcoef([r for r,z in rtargets],k,[z for r,z in rtargets],sp)
  g['retain'][k]=w;g['details'][f'retain{k}']=det
  if q==4 or sp['depth']=='MYOPIC':
   for r in rs:
    a=r['rd'][str(k)]['a'];aa=r['rd'][str(q)]['a']
    buyrows.append((r,diff(r,k,a,q,aa,mode)))
  else:
   for train,val in folds(rs):
    deep=build(train,sp,min_k=q)
    for r in val:
     j,a=run_path(deep,r,start=q,active=True)
     buyrows.append((r,diff(r,k,r['rd'][str(k)]['a'],j,a,mode)))
  assert len(buyrows)==len(rs)
  w,det=fitcoef([r for r,z in buyrows],k,[z for r,z in buyrows],sp)
  g['buy'][k]=w;g['details'][f'buy{k}']=det
 return g
def fit(rs,sp):
 rr=[r for r in rs if sp['domain']=='UNION' or 'G' in r['occ']]
 assert len(rr)>0
 g=build(rr,sp);g['families']=len({r['family'] for r in rr});g['roots']=len(rr)
 return g
def stream(sp):
 l=read(T/f'{sp}_LOCK.json')
 assert l['plan']==sha(D/'PLAN92.json') and l['binary']==sha(T/'mcts_frozen91') and l['runner']==sha(D/'collect92.py') and l['common']==sha(D/'common92.py')
 for f in l['files']:
  p=T/f['file'];assert sha(p)==f['sha256']
  yield from map(json.loads,gzip.open(p,'rt'))
def load(split,ctx):
 rows=[];meta={}
 for e in stream(split):
  key=(split,e['source'],e['job']['id'],e['seed'],e['color'])
  name='/'.join(map(str,key));assert name not in meta
  meta[name]=dict(family=json.dumps(e['job']['family'],separators=(',',':')),seed=e['seed'],geometry=e['job']['geometry'],source=e['source'])
  for r in e['roots']:
   x=prepared(dict(r,episode=name),ctx);assert x['family']==meta[name]['family'];rows.append(x)
 return rows,meta
def estimate(g,rows,meta,mode='GEOM'):
 sums={k:[0,0] for k in meta};dist=C.Counter();ret=0
 for r in rows:
  if 'G' not in r['occ'] or r['episode'] not in sums:continue
  k,a=geom_stop(r);j,b=run_path(g,r);z=diff(r,k,a,j,b,mode)
  sums[r['episode']][0]+=z[0];sums[r['episode']][1]+=z[1]
  dist[f'{k}->{j}']+=1
  ret+=int(b!=r['rd'][str(j)]['a'])
 fs=C.defaultdict(list)
 for k,z in sums.items():fs[meta[k]['family']].append(z)
 d=sum(sum(z[0] for z in v)/len(v) for v in fs.values())/len(fs);c=sum(sum(z[1] for z in v)/len(v) for v in fs.values())/len(fs)
 return dict(d=d,cost=c,net=d-PRICE*c,families=len(fs),episodes=len(meta),dist=dict(dist),retain=ret)
def native_credit():
 old=read(P91/'GA91.json');kids={c['id']:c['genes'] for c in old['children']};rs=[]
 for sp in ('TRAIN','TEST'):
  l=read(P91/f'{sp}_LOCK.json')
  for f in l['files']:
   p=P91/f['file'];assert sha(p)==f['sha256']
   for e in map(json.loads,gzip.open(p,'rt')):
    rs.extend(r for r in e['roots'] if 'G' in r['occ'] and all(k in r['contrasts']['FULL_G'] for k in kids))
 def v(r,a):
  d,c=r['contrasts']['FULL_G'][a];return d-.01*c
 out={}
 for t,z in old['weights'].items():
  yes=[a for a,g in kids.items() if t in g];no=[a for a,g in kids.items() if t not in g];fs=C.defaultdict(list)
  if yes and no:
   for r in rs:fs[r['family']].append(sum(v(r,a) for a in yes)/len(yes)-sum(v(r,a) for a in no)/len(no))
  n=len(fs);mu=sum(sum(x)/len(x) for x in fs.values())/n if n else 0.
  shr=(361*z['shrunk']+n*(mu*n/(n+8)))/(361+n)
  out[t]=dict(prior=z['shrunk'],credit=mu,families=n,shrunk=shr,multiplicity=max(1,min(32,round(8*math.exp(max(-2,min(2,shr/.05)))))))
 return dict(weights=out,roots=len(rs),programs=len(rs)*len(kids),parents=kids,prior=sha(P91/'GA91.json'),scope='prior aggregated history plus separately estimated G-occupied Origin91 native within-three-parent utility contrast; not causal gene effect')
def main():
 ctx=setup();h1,m1=load('RETAINED',ctx);h2,m2=load('HIST',ctx);tr,mt=load('TRAIN',ctx);hist=h1+h2
 f=sorted({z['family'] for z in mt.values()});assert len(f)==16 and not set(f)&{x['family'] for x in hist}
 cache={}
 def cv(sp):
  key=json.dumps(sp,sort_keys=True)
  if key in cache:return cache[key]
  out=[];sensitivity=[];cases=C.defaultdict(list)
  for i in range(3):
   fs=set(f[i::3]);g=fit(hist+[r for r in tr if r['family'] not in fs],sp);val=[r for r in tr if r['family'] in fs];mm={k:x for k,x in mt.items() if x['family'] in fs}
   out.append(estimate(g,val,mm,'GEOM'));sensitivity.append(estimate(g,val,mm,'FULL_G'))
   for seed in ctx['plan']['seeds']:
    for geo in ('central','whole'):
     sub={k:v for k,v in mm.items() if v['seed']==seed and v['geometry']==geo}
     if sub:cases[seed,geo].append(estimate(g,val,sub,'GEOM')['net'])
  n=sum(x['families'] for x in out);net=sum(x['net']*x['families'] for x in out)/n
  v=[round(1e6*sum(cases[s,j])/len(cases[s,j])) if cases[s,j] else 0 for s in ctx['plan']['seeds'] for j in ('central','whole')]
  cache[key]=(net,v,out,sensitivity);return cache[key]
 genes={f'S{i:02}':g for i,g in enumerate(BASE)};scores={a:cv(compile92(g)) for a,g in genes.items()}
 old=read(P91/'CANDIDATES91.json')['weights'];native=native_credit();prior={'RETAIN':native['weights']['RETAIN']['multiplicity'],'FISH':native['weights']['FISH']['multiplicity'],'JOINT':native['weights']['SUSC']['multiplicity'],'CORE':old.get('GEO',{}).get('multiplicity',8),'DROP':8,'TEACHER':old.get('PRIOR',{}).get('multiplicity',8),'LEARN':old.get('POST',{}).get('multiplicity',8),'G':old.get('G',{}).get('multiplicity',8),'UNION':old.get('DUAL',{}).get('multiplicity',8)}
 weights={}
 for token in TOKENS:
  w=prior.get(token,8);yes=[scores[a][0] for a,g in genes.items() if token in g];no=[scores[a][0] for a,g in genes.items() if token not in g];cr=sum(yes)/len(yes)-sum(no)/len(no) if yes and no else 0.
  weights[token]=dict(prior=w,credit=cr,multiplicity=max(1,min(48,round(w*math.exp(max(-1,min(1,cr/.05)))))))
 pop=list(genes.values());scores0={i:scores[a][1] for i,a in enumerate(genes)};ident={tuple(g):a for a,g in genes.items()}
 bank=[t for t,v in weights.items() for _ in range(v['multiplicity'])];used={json.dumps(compile92(g),sort_keys=True) for g in pop};rng=random.Random(202611309202);kids=[]
 for a in sorted(genes,key=lambda a:(scores[a][0],a))[:3]:
  for it in range(1,3001):
   partner=_lexicase(pop,scores0,rng);g=_mutate(_cross(genes[a],partner,rng,8),rng,bank,8);k=json.dumps(compile92(g),sort_keys=True)
   if k not in used and set(g)&set(genes[a]):
    n=f'SX{len(kids)}';genes[n]=g;scores[n]=cv(compile92(g));used.add(k);kids.append(dict(id=n,parents=[a,ident[tuple(partner)]],genes=g,attempt=it));break
  else:raise RuntimeError(a)
 out={}
 for a,g in genes.items():
  out[a]=fit(hist+tr,compile92(g));out[a]['genes']=g
  print('FIT',a,g,'OOF',scores[a][0],flush=True)
 best=max(genes,key=lambda a:(scores[a][0],a))
 arms=['COMPACT_GEOM','FULL_G','COMPACT_T','KX5','PROBE1','NATIVE_SEQ','COMPACT_SEQ',*genes]
 z=dict(candidates=out,native_arm=best,cal_arms=arms,cv={a:dict(net=v[0],cases=v[1],folds=v[2],sensitivity=v[3]) for a,v in scores.items()},weights=weights,native_credit=native,children=kids,rows=dict(RETAINED=len(h1),HIST=len(h2),TRAIN=len(tr)),episodes=len(m1)+len(m2)+len(mt),eligible_families=len({r['family'] for r in hist+tr}),plan=sha(D/'PLAN92.json'),binary=sha(T/'mcts_frozen91'),locks={s:sha(T/f'{s}_LOCK.json') for s in ('RETAINED','HIST','TRAIN')},fit=sha(D/'fit92.py'),policy=sha(D/'policy92.py'),scope='nested held-family deeper-policy labels; fixed continuation G/T distinct; union occupancy explicit proposal distribution; actual whole-game CAL selection')
 (D/'CANDIDATES92.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('FIT92',z['rows'],'episodes',z['episodes'],'families',z['eligible_families'],'native',best,'children',kids,'native credit roots',native['roots'],flush=True)
if __name__=='__main__':main()
