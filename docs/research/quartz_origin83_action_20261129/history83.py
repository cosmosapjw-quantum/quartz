from paths83 import D,ROOT,P80,P81,P82,read,sha
from action83 import extract
from ga_ops83 import _lexicase,_cross,_mutate
from history82 import reduced,utility,weighted_mean,GENES
import json,gzip,math,random,collections as C
def rawhist():
 from data80 import rows as r80
 from data81 import rows as r81
 from data82 import rows as r82
 rs=[];sources={}
 for origin,p,reader in [(80,P80,r80),(81,P81,r81),(82,P82,r82)]:
  for sp in ('TRAIN','CAL','TEST'):
   for lock in [f'{sp}_LOCK.json']+(['CHILD_LOCK.json'] if origin==80 and sp=='TRAIN' else []):
    sources[str((p/lock).relative_to(ROOT))]=sha(p/lock)
   for r in reader(sp,p):rs.append((origin,r))
 return rs,sources
def main():
 rr,sources=rawhist();assert len(rr)==531
 xs=[reduced(r,o) for o,r in rr]
 action=[extract(r,o,'STATELESS') for o,r in rr]
 # Exact oriented board+checkpoint+action. Canonical D4 families are split groups,
 # but do not merge orientations because the trained evaluator is not equivariant.
 seen={};unique=[];dup=0
 for row in action:
  keep={}
  for a,z in row['labels'].items():
   key=(row['seed'],tuple(map(tuple,row['board'])),a,row['anchor'])
   if key in seen:
    assert seen[key]==z['z'],('label conflict',key);dup+=1;continue
   seen[key]=z['z'];keep[a]=z
  if keep:unique.append(dict(row,labels=keep))
 p=read(P82/'PLAN82.json');arms=p['arms'];ids=[a for a in sorted(arms) if a.startswith(('G','M','REVIVE_'))]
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
 used=set(ident);rng=random.Random(2026112983);children=[]
 for low in sorted(inp,key=lambda a:(sum(a[2]),a[0]))[:6]:
  for i in range(1,2001):
   partner=_lexicase(pop,scores,rng);g=_mutate(_cross(low[1],partner,rng,7),rng,bank,7)
   if tuple(g) not in used and set(g)&(set(low[1])-{'DUAL'}):
    used.add(tuple(g));children.append(dict(id=f'M83_{len(children)}',parents=[low[0],ident[tuple(partner)]],genes=g,attempts=i));break
  else:raise RuntimeError(low[0])
 z=dict(sources=sources,archive_sha256='937ddfd13e860162e6bf454d0b3178c64d34a59de5c0d1df98dc513020f678ee',original_ga_sha256='623b439d50d2a44e6b44c2c7616469d5ed62d7ff699896afe9b9b42b04d2b061',operator_extract_sha256=sha(D/'ga_ops83.py'),protected_verify=53,selftest3=16,seed=2026112983,population=len(inp),input=inp,weights=weights,children=children,root_cases=len(xs),families=len({r['family'] for r in xs}),program_labels=sum(len(r['arms']) for r in xs),unique_action_labels=len(seen),deduplicated_action_labels=dup)
 (D/'GA83.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
 with (D/'HIST83.json.gz').open('wb') as f:
  with gzip.GzipFile(fileobj=f,mode='wb',mtime=0,filename='') as zz:zz.write(json.dumps(unique,separators=(',',':'),sort_keys=True).encode())
 print({k:v for k,v in z.items() if k in ('root_cases','families','program_labels','unique_action_labels','deduplicated_action_labels','population','children')},'weights',{g:v['multiplicity'] for g,v in weights.items()},flush=True)
if __name__=='__main__':main()
