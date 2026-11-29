"""Historical raw terminal records -> signed actor-cost labels and weighted mutation."""
from paths82 import D,ROOT,P81,P80,T,read,sha
from policy81 import evidence
import math,json,gzip,collections as C,random
from ga_ops82 import _lexicase,_cross,_mutate
GENES=['GAP','SUSC','JSD','GEOM','PREC','LATE','DUAL','CLIP','SHRINK','PRIOR','FISH','RESID','NOVEL','FOCUS','FRONT','RETAIN','VOTE']
def reduced(r,origin):
 base=r['arms']['C0'];a0=base['chosen'];cont=r['continuations']
 def future(a,mode):return sum(z['nn'] for z in cont[str(a)][mode]['rows'] if z['role']=='Q')
 b=[future(a0,k) for k in ('C0','U8')]
 out={}
 for a,x in r['arms'].items():
  m=x['chosen'];f=[future(m,k)-v for k,v in zip(('C0','U8'),b)]
  d=[cont[str(m)][k]['payoff']-cont[str(a0)][k]['payoff'] for k in ('C0','U8')]
  assert d==x['delta']
  y=evidence(x['result'],x['decision'],m);assert (y==0)==(m==a0)
  cost=x['result']['actual_nn']-base['result']['actual_nn']
  assert cost>=0
  if y==0:assert d==[0,0] and f==[0,0]
  out[a]=[y,d,f,cost]
 return dict(origin=origin,family=str(origin)+':'+str(r['job']['id']),opening=r['job']['opening'],history=r['history'],seed=r['seed'],geometry=r['job']['geometry'],bin=r['bin'],arms=out)
def loadhist():
 from data80 import rows as r80
 from data81 import rows as r81
 rr=[];sources={}
 for origin,p,reader in [(80,P80,r80),(81,P81,r81)]:
  for sp in ('TRAIN','CAL','TEST'):
   for lock in [f'{sp}_LOCK.json']+(['CHILD_LOCK.json'] if origin==80 and sp=='TRAIN' else []):
    sources[str((p/lock).relative_to(ROOT))]=sha(p/lock)
   rr.extend(reduced(r,origin) for r in reader(sp,p))
 return rr,sources
def utility(x,price=.01):return x[1][0]-price*(x[2][0]+x[3])
def weighted_mean(items,default=0.):
 groups=C.defaultdict(list)
 for key,v in items:groups[key].append(v)
 return (sum(sum(v)/len(v) for v in groups.values())/len(groups) if groups else default),len(groups)
def main():
 rr,sources=loadhist();assert len(rr)==382,len(rr)
 p=read(P81/'PLAN81.json');arms=p['arms'];ids=[a for a in sorted(arms) if a.startswith(('G','M','REVIVE_'))];assert len(ids)==52
 # A gene's marginal score is centered within root; this is selection credit, not causal attribution.
 credits={g:[] for g in GENES}
 for r in rr:
  for g in GENES:
   u=[utility(r['arms'][a]) for a in ids if a in r['arms'] and g in arms[a]['genes']]
   v=[utility(r['arms'][a]) for a in ids if a in r['arms'] and g not in arms[a]['genes']]
   if u and v:credits[g].append((r['family'],sum(u)/len(u)-sum(v)/len(v)))
 weights={}
 for g,zz in credits.items():
  mu,n=weighted_mean(zz);post=mu*n/(n+8)
  weights[g]=dict(mean=mu,families=n,shrunk=post,multiplicity=max(1,min(32,round(8*math.exp(max(-2,min(2,post/.05)))))))
 bank=[g for g in GENES for _ in range(weights[g]['multiplicity'])]
 inp=[]
 for a in ids:
  vals=[]
  for s in p['seeds']:
   for geo in ('central','whole'):
    v,n=weighted_mean((r['family'],utility(r['arms'][a])) for r in rr if r['seed']==s and r['geometry']==geo and a in r['arms'])
    assert n
    vals.append(round(1e6*v*n/(n+4)))
  inp.append([a,arms[a]['genes'],vals])
 pop=[a[1] for a in inp];scores={i:a[2] for i,a in enumerate(inp)};ident={tuple(a[1]):a[0] for a in inp}
 assert len(ident)==len(inp)
 seen=set(ident);rng=random.Random(2026112982);children=[]
 for low in sorted(inp,key=lambda a:(sum(a[2]),a[0]))[:6]:
  for i in range(1,2001):
   partner=_lexicase(pop,scores,rng);g=_mutate(_cross(low[1],partner,rng,7),rng,bank,7)
   if tuple(g) not in seen and set(g)&(set(low[1])-{'DUAL'}):
    seen.add(tuple(g));children.append(dict(id=f'M82_{len(children)}',parents=[low[0],ident[tuple(partner)]],genes=g,attempts=i));break
  else:raise RuntimeError(low[0])
 out=dict(archive_sha256='937ddfd13e860162e6bf454d0b3178c64d34a59de5c0d1df98dc513020f678ee',original_ga_sha256='623b439d50d2a44e6b44c2c7616469d5ed62d7ff699896afe9b9b42b04d2b061',operator_extract_sha256=sha(D/'ga_ops82.py'),protected_verify=53,selftest3=16,weights=weights,population=len(inp),input=inp,children=children,sources=sources,seed=2026112982,scope='historical 80/81 all old root splits as development; fixed actor payoff minus .01 signed total incremental actor calls; family-normalized marginal gene credit; exact original operator source; repeated weighted gene list')
 (D/'GA82.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
 with (D/'HIST82.json.gz').open('wb') as f:
  with gzip.GzipFile(fileobj=f,mode='wb',mtime=0,filename='') as z:z.write(json.dumps(rr,separators=(',',':'),sort_keys=True).encode())
 print('HISTORY',len(rr),'families',len({r['family'] for r in rr}),'arm-labels',sum(len(r['arms']) for r in rr),'GA',len(inp),children,'weights',{g:v['multiplicity'] for g,v in weights.items()},flush=True)
if __name__=='__main__':main()
