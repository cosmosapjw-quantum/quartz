from paths89 import D,ROOT,P88,P87,P86,P85,P84,P83,read,sha
from history83 import rawhist,reduced,utility,weighted_mean,GENES
from data83 import rows,unique
from action83 import extract
from ga_ops89 import _lexicase,_cross,_mutate
import json,gzip,math,random,collections as C
def main():
 rr,sources=rawhist();assert len(rr)==531
 for sp in ('TRAIN','CAL','TEST'):
  sources[str((P83/f'{sp}_LOCK.json').relative_to(ROOT))]=sha(P83/f'{sp}_LOCK.json')
  rr.extend((83,r) for r in rows(sp,P83))
 assert len(rr)==651
 from data84 import rows as r84
 for sp in ('TRAIN','CAL','TEST'):
  sources[str((P84/f'{sp}_LOCK.json').relative_to(ROOT))]=sha(P84/f'{sp}_LOCK.json')
  rr.extend((84,r) for r in r84(sp,P84))
 assert len(rr)==727
 from data85 import rows as r85
 for sp in ('TRAIN','CAL','TEST'):
  sources[str((P85/f'{sp}_LOCK.json').relative_to(ROOT))]=sha(P85/f'{sp}_LOCK.json')
  rr.extend((85,r) for r in r85(sp,P85))
 assert len(rr)==800
 from data86 import rows as r86
 for sp in ('TRAIN','CAL','TEST'):
  sources[str((P86/f'{sp}_LOCK.json').relative_to(ROOT))]=sha(P86/f'{sp}_LOCK.json')
  rr.extend((86,r) for r in r86(sp,P86))
 assert len(rr)==866
 from data87 import rows as r87
 for sp in ('TRAIN','CAL','TEST'):
  sources[str((P87/f'{sp}_LOCK.json').relative_to(ROOT))]=sha(P87/f'{sp}_LOCK.json')
  rr.extend((87,r) for r in r87(sp,P87))
 assert len(rr)==984
 from data88 import rows as r88
 for sp in ('TRAIN','CAL','TEST'):
  sources[str((P88/f'{sp}_LOCK.json').relative_to(ROOT))]=sha(P88/f'{sp}_LOCK.json')
  rr.extend((88,r) for r in r88(sp,P88))
 assert len(rr)==1153
 xs=[reduced(r,o) for o,r in rr];p=read(P88/'PLAN88.json');arms=p['arms'];ids=[a for a in sorted(arms) if a.startswith(('G','M','REVIVE_'))]
 credits={g:[] for g in GENES}
 for r in xs:
  for g in GENES:
   u=[utility(r['arms'][a]) for a in ids if a in r['arms'] and g in arms[a]['genes']];v=[utility(r['arms'][a]) for a in ids if a in r['arms'] and g not in arms[a]['genes']]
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
    v,n=weighted_mean((r['family'],utility(r['arms'][a])) for r in xs if r['seed']==s and r['geometry']==geo and a in r['arms']);assert n
    vals.append(round(1e6*v*n/(n+4)))
  inp.append([a,arms[a]['genes'],vals])
 pop=[a[1] for a in inp];scores={i:a[2] for i,a in enumerate(inp)};ident={tuple(a[1]):a[0] for a in inp};assert len(ident)==len(inp)
 used=set(ident);rng=random.Random(2026113089);children=[]
 for low in sorted(inp,key=lambda a:(sum(a[2]),a[0]))[:6]:
  for i in range(1,2001):
   partner=_lexicase(pop,scores,rng);g=_mutate(_cross(low[1],partner,rng,7),rng,bank,7)
   if tuple(g) not in used and set(g)&(set(low[1])-{'DUAL'}):
    used.add(tuple(g));children.append(dict(id=f'M89_{len(children)}',parents=[low[0],ident[tuple(partner)]],genes=g,attempts=i));break
  else:raise RuntimeError(low[0])
 hist=[extract(r,o,'HISTORY82') for o,r in rr if o>=83]
 u,n,dup=unique(hist)
 z=dict(sources=sources,operator_extract_sha256=sha(D/'ga_ops89.py'),parent_ga=sha(P88/'GA88.json'),seed=2026113089,population=len(inp),input=inp,weights=weights,children=children,root_cases=len(xs),families=len({r['family'] for r in xs}),program_labels=sum(len(r['arms']) for r in xs),history_roots=len(hist),history_unique=n,history_duplicate=dup,scope='native mutation credit pooled across both regimes as proposal prior only; action fit HISTORY82 only')
 (D/'GA89.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
 with gzip.open(D/'HIST89.json.gz','wt') as f:json.dump(hist,f,separators=(',',':'),sort_keys=True)
 print({k:v for k,v in z.items() if k not in ('sources','input')},flush=True)
if __name__=='__main__':main()
